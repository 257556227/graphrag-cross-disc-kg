#!/usr/bin/env python3
"""Fix trainer.py import issue"""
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

# 查看trainer.py中的import
print("=== 查看trainer.py中的import ===")
run_command(client, """
    cd /root/autodl-tmp/graphrag2/third_party/SimKGC
    head -20 trainer.py
""")

# 修改import
print("\n=== 修改import ===")
run_command(client, """
    cd /root/autodl-tmp/graphrag2/third_party/SimKGC

    # 备份原文件
    cp trainer.py trainer.py.bak

    # 修改import
    sed -i 's/from transformers import AdamW/from torch.optim import AdamW/' trainer.py

    echo "修改后的import:"
    head -20 trainer.py
""")

client.close()
