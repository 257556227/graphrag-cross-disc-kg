#!/usr/bin/env python3
"""Check C-TWD-SimKGC training progress"""
import paramiko

SSH_HOST = "connect.westc.seetacloud.com"
SSH_PORT = 47709
SSH_USER = "root"
SSH_PASS = "mDokHTk9WBWk"
SIMKGC_DIR = "/root/autodl-tmp/graphrag2/third_party/SimKGC"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(SSH_HOST, port=SSH_PORT, username=SSH_USER, password=SSH_PASS)

# Check training process
stdin, stdout, stderr = client.exec_command('ps aux | grep main_community | grep -v grep', timeout=10)
proc = stdout.read().decode('utf-8').strip()
print(f"Process: {'Running' if proc else 'Not running'}")
if proc:
    print(proc[:200])

# Check latest log
for lam in ['0.1', '0.05', '0.01']:
    stdin, stdout, stderr = client.exec_command(f'tail -20 {SIMKGC_DIR}/train_ctwd_l{lam}.txt 2>/dev/null', timeout=10)
    out = stdout.read().decode('utf-8').strip()
    if out:
        print(f"\n=== lambda={lam} ===")
        print(out)

# Check checkpoint
stdin, stdout, stderr = client.exec_command(f'ls -la {SIMKGC_DIR}/checkpoint/wn18rr_ctwd_l0.1/ 2>/dev/null', timeout=10)
out = stdout.read().decode('utf-8').strip()
if out:
    print(f"\n=== Checkpoint ===")
    print(out)

client.close()
