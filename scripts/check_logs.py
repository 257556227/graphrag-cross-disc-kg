#!/usr/bin/env python3
"""Check training logs"""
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

client = ssh_connect()

# 获取最新日志
stdin, stdout, stderr = client.exec_command(
    "cd /root/autodl-tmp/graphrag2/third_party/SimKGC && tail -20 train_log.txt",
    timeout=60
)
print(stdout.read().decode('utf-8'))

client.close()
