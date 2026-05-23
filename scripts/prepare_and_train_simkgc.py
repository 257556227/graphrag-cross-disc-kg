#!/usr/bin/env python3
"""Prepare SimKGC and start training"""
import paramiko
import time

SSH_HOST = "connect.westc.seetacloud.com"
SSH_PORT = 47709
SSH_USER = "root"
SSH_PASS = "mDokHTk9WBWk"
PYTHON_PATH = "/root/autodl-tmp/conda_envs/test/bin/python"
BERT_PATH = "/root/autodl-tmp/graphrag2/models/google-bert/bert-base-uncased"

def ssh_connect():
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(SSH_HOST, port=SSH_PORT, username=SSH_USER, password=SSH_PASS)
    return client

def run_command(client, cmd, timeout=600):
    print(f"\n>>> {cmd[:80]}...")
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)

    while not stdout.channel.exit_status_ready():
        if stdout.channel.recv_ready():
            print(stdout.channel.recv(1024).decode('utf-8'), end='')
        time.sleep(0.1)

    output = stdout.read().decode('utf-8')
    print(output)
    err = stderr.read().decode('utf-8')
    if err:
        print(f"STDERR: {err}")

    return stdout.channel.exit_status

def main():
    print("=== 准备SimKGC并开始训练 ===")

    client = ssh_connect()

    try:
        # Step 1: 创建软链接
        print("\n=== Step 1: 链接BERT模型 ===")
        run_command(client, f"""
            cd /root/autodl-tmp/graphrag2/third_party/SimKGC
            mkdir -p pretrained_models

            # 创建软链接
            ln -sf {BERT_PATH} pretrained_models/bert-base-uncased

            echo "检查链接:"
            ls -la pretrained_models/
            ls -la pretrained_models/bert-base-uncased/
        """)

        # Step 2: 运行预处理
        print("\n=== Step 2: 运行预处理 ===")
        run_command(client, f"""
            cd /root/autodl-tmp/graphrag2/third_party/SimKGC

            # 检查是否已有预处理文件
            if ls data/WN18RR/*.json 1> /dev/null 2>&1; then
                echo "预处理文件已存在"
            else
                echo "运行预处理..."
                {PYTHON_PATH} preprocess.py --task wn18rr
            fi

            echo "检查预处理文件:"
            ls -la data/WN18RR/
        """, timeout=600)

        # Step 3: 检查GPU
        print("\n=== Step 3: 检查GPU状态 ===")
        run_command(client, """
            nvidia-smi
        """)

        # Step 4: 开始训练
        print("\n=== Step 4: 开始训练 ===")
        print("配置: lr=5e-5, batch=1024, epochs=50, mean pooling")
        print("预计时间: 24-48小时")
        print("")

        # 使用nohup后台运行
        run_command(client, f"""
            cd /root/autodl-tmp/graphrag2/third_party/SimKGC

            # 创建checkpoint目录
            mkdir -p checkpoint/wn18rr

            # 创建训练脚本
            cat > run_train.sh << 'SCRIPT'
#!/bin/bash
cd /root/autodl-tmp/graphrag2/third_party/SimKGC

{PYTHON_PATH} -u main.py \\
    --task wn18rr \\
    --pretrained-model pretrained_models/bert-base-uncased \\
    --pooling mean \\
    --lr 5e-5 \\
    --use-link-graph \\
    --train-path data/WN18RR/train.txt.json \\
    --valid-path data/WN18RR/valid.txt.json \\
    --batch-size 1024 \\
    --print-freq 20 \\
    --additive-margin 0.02 \\
    --use-amp \\
    --use-self-negative \\
    --pre-batch 0 \\
    --finetune-t \\
    --epochs 50 \\
    --workers 4 \\
    --max-to-keep 3 \\
    --model-dir checkpoint/wn18rr \\
    2>&1 | tee train_log.txt
SCRIPT

            chmod +x run_train.sh

            # 后台运行
            nohup bash run_train.sh > train_nohup.log 2>&1 &

            echo "训练已启动，PID: $!"
            sleep 2
            tail -20 train_nohup.log
        """, timeout=30)

        # Step 5: 验证训练已启动
        print("\n=== Step 5: 验证训练状态 ===")
        run_command(client, """
            cd /root/autodl-tmp/graphrag2/third_party/SimKGC

            echo "检查训练进程:"
            ps aux | grep "main.py" | grep -v grep

            echo ""
            echo "检查日志:"
            tail -30 train_nohup.log 2>/dev/null || echo "日志文件不存在"
        """)

        print("\n=== 训练已启动 ===")
        print("使用以下命令监控:")
        print("  ssh -p 47709 root@connect.westc.seetacloud.com")
        print("  cd /root/autodl-tmp/graphrag2/third_party/SimKGC")
        print("  tail -f train_log.txt")

    finally:
        client.close()

if __name__ == "__main__":
    main()
