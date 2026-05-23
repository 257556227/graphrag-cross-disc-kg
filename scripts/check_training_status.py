#!/usr/bin/env python3
"""Check training status"""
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
    ps aux | grep "main.py" | grep -v grep
""")

# 检查日志
print("\n=== 检查训练日志 ===")
run_command(client, """
    cd /root/autodl-tmp/graphrag2/third_party/SimKGC
    tail -50 train_nohup.log 2>/dev/null || echo "日志文件不存在"
""")

# 检查GPU使用
print("\n=== 检查GPU使用 ===")
run_command(client, """
    nvidia-smi
""")

client.close()
