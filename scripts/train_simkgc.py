#!/usr/bin/env python3
"""SimKGC training script for WN18RR reproduction"""
import paramiko
import time

SSH_HOST = "connect.westc.seetacloud.com"
SSH_PORT = 47709
SSH_USER = "root"
SSH_PASS = "mDokHTk9WBWk"

def ssh_connect():
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(SSH_HOST, port=SSH_PORT, username=SSH_USER, password=SSH_PASS)
    return client

def run_command(client, cmd, timeout=86400):  # 24小时超时
    """执行远程命令并打印输出"""
    print(f"\n>>> 执行: {cmd[:100]}...")
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)

    while not stdout.channel.exit_status_ready():
        if stdout.channel.recv_ready():
            print(stdout.channel.recv(1024).decode('utf-8'), end='')
        time.sleep(0.1)

    print(stdout.read().decode('utf-8'))
    err = stderr.read().decode('utf-8')
    if err:
        print(f"STDERR: {err}")

    return stdout.channel.exit_status

def main():
    print("=== 开始SimKGC训练 ===")

    client = ssh_connect()

    try:
        # 检查预处理是否完成
        print("\n=== 检查预处理状态 ===")
        run_command(client, """
            cd /root/autodl-tmp/graphrag2/third_party/SimKGC
            if ls data/WN18RR/*.json 1> /dev/null 2>&1; then
                echo "预处理文件存在"
                ls -la data/WN18RR/*.json
            else
                echo "错误：预处理文件不存在，请先运行download_bert_and_preprocess.py"
                exit 1
            fi
        """)

        # 检查GPU
        print("\n=== 检查GPU状态 ===")
        run_command(client, """
            nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
        """)

        # 开始训练
        print("\n=== 开始训练SimKGC ===")
        print("配置：lr=5e-5, batch=1024, epochs=50, mean pooling, use-link-graph")
        print("预计训练时间：24-48小时")
        print("")

        run_command(client, """
            cd /root/autodl-tmp/graphrag2/third_party/SimKGC

            # 创建checkpoint目录
            mkdir -p checkpoint/wn18rr

            # 训练命令（使用原论文配置）
            python3 -u main.py \
                --task wn18rr \
                --pretrained-model pretrained_models/bert-base-uncased \
                --pooling mean \
                --lr 5e-5 \
                --use-link-graph \
                --train-path data/WN18RR/train.txt.json \
                --valid-path data/WN18RR/valid.txt.json \
                --batch-size 1024 \
                --print-freq 20 \
                --additive-margin 0.02 \
                --use-amp \
                --use-self-negative \
                --pre-batch 0 \
                --finetune-t \
                --epochs 50 \
                --workers 4 \
                --max-to-keep 3 \
                --model-dir checkpoint/wn18rr \
                2>&1 | tee train_log.txt

            echo "训练完成"
        """, timeout=172800)  # 48小时超时

        # 评估
        print("\n=== 运行评估 ===")
        run_command(client, """
            cd /root/autodl-tmp/graphrag2/third_party/SimKGC

            # 评估最佳checkpoint
            python3 evaluate.py \
                --task wn18rr \
                --pretrained-model pretrained_models/bert-base-uncased \
                --checkpoint checkpoint/wn18rr/model_best.mdl \
                --test-path data/WN18RR/test.txt.json \
                --dev-path data/WN18RR/valid.txt.json \
                2>&1 | tee eval_log.txt

            echo "评估完成"
        """, timeout=7200)  # 2小时超时

        # 保存结果
        print("\n=== 保存结果 ===")
        run_command(client, """
            cd /root/autodl-tmp/graphrag2/third_party/SimKGC

            # 创建结果目录
            mkdir -p results

            # 保存训练日志
            cp train_log.txt results/
            cp eval_log.txt results/

            # 显示最终结果
            echo "=== 最终结果 ==="
            tail -50 eval_log.txt
        """)

        print("\n=== SimKGC训练和评估完成 ===")

    finally:
        client.close()

if __name__ == "__main__":
    main()
