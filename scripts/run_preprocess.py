#!/usr/bin/env python3
"""Run preprocessing for SimKGC"""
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

# 检查preprocess.py的assert
print("=== 检查preprocess.py的assert ===")
run_command(client, """
    cd /root/autodl-tmp/graphrag2/third_party/SimKGC
    grep -n "assert" preprocess.py
""")

# 尝试运行预处理并查看详细错误
print("\n=== 尝试运行预处理 ===")
run_command(client, f"""
    cd /root/autodl-tmp/graphrag2/third_party/SimKGC
    {PYTHON_PATH} preprocess.py --task wn18rr 2>&1
""", timeout=60)

client.close()
