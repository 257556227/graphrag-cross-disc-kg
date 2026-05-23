#!/usr/bin/env python3
"""Run correct preprocessing for SimKGC"""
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

# 运行正确的预处理
print("=== 运行正确的预处理 ===")
run_command(client, f"""
    cd /root/autodl-tmp/graphrag2/third_party/SimKGC

    {PYTHON_PATH} preprocess.py \\
        --task wn18rr \\
        --train-path data/WN18RR/train.txt \\
        --valid-path data/WN18RR/valid.txt \\
        --test-path data/WN18RR/test.txt
""", timeout=300)

# 检查生成的文件
print("\n=== 检查生成的文件 ===")
run_command(client, """
    cd /root/autodl-tmp/graphrag2/third_party/SimKGC
    ls -la data/WN18RR/
""")

client.close()
