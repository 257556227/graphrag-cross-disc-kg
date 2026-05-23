#!/usr/bin/env python3
"""Kill zombie processes and check GPU status."""
import paramiko
import time

HOST = 'connect.westc.seetacloud.com'
PORT = 47709
USER = 'root'
PASS = 'mDokHTk9WBWk'

def ssh_cmd(cmd, timeout=30):
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(HOST, port=PORT, username=USER, password=PASS, timeout=15)
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    time.sleep(1)
    out = stdout.read().decode()
    err = stderr.read().decode()
    client.close()
    return out, err

print("=== Kill zombie processes ===")
out, err = ssh_cmd("pkill -9 -f 'python.*train' 2>/dev/null; pkill -9 -f 'python.*eval' 2>/dev/null; echo done", timeout=10)
print(f"Output: {out.strip()}")

print("\n=== GPU status ===")
out, err = ssh_cmd("nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader 2>/dev/null || echo 'no GPU processes'", timeout=10)
print(f"GPU: {out.strip()}")

out, err = ssh_cmd("nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo 'no GPU'", timeout=10)
print(f"GPU info: {out.strip()}")

print("\n=== Remaining Python processes ===")
out, err = ssh_cmd("ps aux | grep python | grep -v grep | wc -l", timeout=10)
print(f"Python process count: {out.strip()}")

print("\n=== Free disk space ===")
out, err = ssh_cmd("df -h /root/autodl-tmp 2>/dev/null | tail -1", timeout=10)
print(f"Disk: {out.strip()}")