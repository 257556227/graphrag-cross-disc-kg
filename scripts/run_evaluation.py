#!/usr/bin/env python3
"""Run SimKGC evaluation"""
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

def run_command(client, cmd, timeout=300):
    print(f"\n>>> {cmd[:100]}...")
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    print(stdout.read().decode('utf-8'))
    err = stderr.read().decode('utf-8')
    if err:
        print(f"STDERR: {err}")

client = ssh_connect()

# 查看评估脚本
print("=== 查看评估脚本 ===")
run_command(client, """
    cd /root/autodl-tmp/graphrag2/third_party/SimKGC
    cat scripts/eval.sh
""")

# 运行评估
print("\n=== 运行评估 ===")
run_command(client, f"""
    cd /root/autodl-tmp/graphrag2/third_party/SimKGC

    {PYTHON_PATH} evaluate.py \\
        --task wn18rr \\
        --pretrained-model pretrained_models/bert-base-uncased \\
        --checkpoint checkpoint/wn18rr/model_best.mdl \\
        --test-path data/WN18RR/test.txt.json \\
        --dev-path data/WN18RR/valid.txt.json \\
        2>&1 | tee eval_log.txt
""", timeout=600)

# 保存结果
print("\n=== 保存结果 ===")
run_command(client, """
    cd /root/autodl-tmp/graphrag2/third_party/SimKGC
    mkdir -p results
    cp eval_log.txt results/
    echo "评估结果:"
    tail -30 eval_log.txt
""")

client.close()
