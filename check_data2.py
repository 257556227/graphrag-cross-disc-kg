#!/usr/bin/env python3
import paramiko
import time

host = 'connect.westc.seetacloud.com'
port = 47709
username = 'root'
password = 'mDokHTk9WBWk'

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(host, port=port, username=username, password=password, timeout=30)

# Check the WN18RR data structure
commands = [
    "ls -la /root/autodl-tmp/graphrag2/data/wn18rr/WN18RR/",
    "head -5 /root/autodl-tmp/graphrag2/data/wn18rr/WN18RR/train.txt",
    "head -5 /root/autodl-tmp/graphrag2/data/wn18rr/WN18RR/test.txt",
]

for cmd in commands:
    stdin, stdout, stderr = client.exec_command(cmd)
    print(f"\n=== {cmd} ===")
    print(stdout.read().decode())

client.close()