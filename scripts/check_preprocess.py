#!/usr/bin/env python3
"""Check preprocess requirements"""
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
    print(f"\n>>> {cmd[:80]}...")
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    print(stdout.read().decode('utf-8'))
    err = stderr.read().decode('utf-8')
    if err:
        print(f"STDERR: {err}")

client = ssh_connect()

# 检查preprocess.py需要什么
print("=== 检查preprocess.py ===")
run_command(client, """
    cd /root/autodl-tmp/graphrag2/third_party/SimKGC
    head -50 preprocess.py
""")

# 检查train.txt格式
print("\n=== 检查train.txt格式 ===")
run_command(client, """
    cd /root/autodl-tmp/graphrag2/third_party/SimKGC
    head -5 data/WN18RR/train.txt
    echo ""
    wc -l data/WN18RR/train.txt
""")

# 检查definitions文件
print("\n=== 检查definitions文件 ===")
run_command(client, """
    cd /root/autodl-tmp/graphrag2/third_party/SimKGC
    head -5 data/WN18RR/wordnet-mlj12-definitions.txt
    wc -l data/WN18RR/wordnet-mlj12-definitions.txt
""")

client.close()
