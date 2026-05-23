#!/usr/bin/env python3
"""Check training result"""
import paramiko

SSH_HOST = "connect.westc.seetacloud.com"
SSH_PORT = 47709
SSH_USER = "root"
SSH_PASS = "mDokHTk9WBWk"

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

# 检查训练进程
print("=== 检查训练进程 ===")
run_command(client, """
    ps aux | grep "main.py" | grep -v grep | head -3
""")

# 检查最新日志
print("\n=== 检查最新日志 ===")
run_command(client, """
    cd /root/autodl-tmp/graphrag2/third_party/SimKGC
    tail -30 train_log.txt
""")

# 检查checkpoint
print("\n=== 检查checkpoint ===")
run_command(client, """
    cd /root/autodl-tmp/graphrag2/third_party/SimKGC
    ls -la checkpoint/wn18rr/
""")

# 检查是否有评估结果
print("\n=== 检查评估结果 ===")
run_command(client, """
    cd /root/autodl-tmp/graphrag2/third_party/SimKGC
    tail -100 train_log.txt | grep -E "MRR|Hits|Eval|Valid"
""")

client.close()
