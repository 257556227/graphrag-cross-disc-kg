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
print("Connected")

# Find data files
commands = [
    "ls -la /root/autodl-tmp/graphrag2/ctwd_kge/data/",
    "find /root/autodl-tmp/graphrag2 -name 'train.txt' 2>/dev/null | head -10",
    "ls /root/autodl-tmp/graphrag2/ctwd_kge/data/WN18RR/ 2>/dev/null || echo 'WN18RR not found'",
]

for cmd in commands:
    stdin, stdout, stderr = client.exec_command(cmd)
    print(f"\n=== {cmd} ===")
    print(stdout.read().decode())

client.close()