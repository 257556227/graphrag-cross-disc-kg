#!/usr/bin/env python3
"""Check existing JSON results and understand experiment status."""
import paramiko
import json
import time

HOST = 'connect.westc.seetacloud.com'
PORT = 47709
USER = 'root'
PASS = 'mDokHTk9WBWk'
PROJECT = '/root/autodl-tmp/graphrag2/ctwd_kge'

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

print("=== Check all JSON result files ===")
out, err = ssh_cmd(f"find {PROJECT}/logs/ -name '*.json' -newer {PROJECT}/checkpoints/vanilla_compex_20260510_014646.pt 2>/dev/null | sort", timeout=10)
print("Result JSONs:", out[:2000] if out else "none")

print("\n=== Check experiment log files ===")
out, err = ssh_cmd(f"ls -la {PROJECT}/logs/*.log 2>/dev/null | tail -20", timeout=10)
print(out[:2000] if out else "none")

print("\n=== Kill any zombie processes ===")
ssh_cmd("pkill -9 -f 'python.*eval' 2>/dev/null; pkill -9 -f 'python.*train' 2>/dev/null; echo done", timeout=10)

print("\n=== Check running processes ===")
out, err = ssh_cmd("ps aux | grep python | grep -v grep | awk '{print $2, $11}' | sort", timeout=10)
print(out[:500] if out else "none")