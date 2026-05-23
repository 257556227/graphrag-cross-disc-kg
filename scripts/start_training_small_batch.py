#!/usr/bin/env python3
"""Start SimKGC training with smaller batch size"""
import paramiko

SSH_HOST = "connect.westc.seetacloud.com"
SSH_PORT = 47709
SSH_USER = "root"
SSH_PASS = "mDokHTk9WBWk"
PYTHON_PATH = "/root/autodl-tmp/conda_envs/test/bin/python"

def ssh_connect():
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(SSH_HOST, port=SSH_PORT, username=SSH_USER, password=SSH_PASS)
    return client

def run_command(client, cmd, timeout=60):
    print(f"\n>>> {cmd[:100]}...")
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    print(stdout.read().decode('utf-8'))
    err = stderr.read().decode('utf-8')
    if err:
        print(f"STDERR: {err}")

client = ssh_connect()

# 创建训练脚本（小batch）
print("=== 创建训练脚本（小batch）===")
run_command(client, f"""
    cd /root/autodl-tmp/graphrag2/third_party/SimKGC

    cat > run_train_small.sh << 'EOF'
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
    --batch-size 32 \\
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
EOF

    chmod +x run_train_small.sh
    echo "训练脚本已创建"
""")

# 启动训练
print("\n=== 启动训练（小batch）===")
run_command(client, """
    cd /root/autodl-tmp/graphrag2/third_party/SimKGC

    # 创建checkpoint目录
    mkdir -p checkpoint/wn18rr

    # 后台运行训练
    nohup bash run_train_small.sh > train_nohup.log 2>&1 &

    echo "训练已启动，PID: $!"
    sleep 5
    tail -30 train_nohup.log
""")

client.close()
