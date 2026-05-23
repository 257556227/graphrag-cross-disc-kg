#!/usr/bin/env python3
"""Check TWD experiment progress"""
import paramiko

SSH_HOST = "connect.westc.seetacloud.com"
SSH_PORT = 47709
SSH_USER = "root"
SSH_PASS = "mDokHTk9WBWk"
SIMKGC_DIR = "/root/autodl-tmp/graphrag2/third_party/SimKGC"

EXPERIMENTS = ['twd_l0.1_eta0.1', 'twd_l0.1_eta0.5', 'twd_l0.1_eta1.0',
               'twd_only_eta0.1', 'comm_only_l0.1']

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(SSH_HOST, port=SSH_PORT, username=SSH_USER, password=SSH_PASS)

# Check GPU usage
stdin, stdout, stderr = client.exec_command('nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader', timeout=10)
gpu = stdout.read().decode('utf-8').strip()
print(f"GPU: {gpu}")

# Check running processes
stdin, stdout, stderr = client.exec_command('ps aux | grep main_twd | grep -v grep', timeout=10)
procs = stdout.read().decode('utf-8').strip()
print(f"\nRunning TWD processes: {'Yes' if procs else 'None'}")
if procs:
    for line in procs.split('\n'):
        print(f"  {line[:150]}")

# Check each experiment
for name in EXPERIMENTS:
    stdin, stdout, stderr = client.exec_command(f'tail -5 {SIMKGC_DIR}/train_{name}.txt 2>/dev/null', timeout=10)
    out = stdout.read().decode('utf-8').strip()
    if out:
        print(f"\n=== {name} ===")
        print(out[-300:])

        # Check for eval
        stdin, stdout, stderr = client.exec_command(f'ls {SIMKGC_DIR}/checkpoint/wn18rr_{name}/eval_*.json 2>/dev/null', timeout=10)
        evals = stdout.read().decode('utf-8').strip()
        if evals:
            print(f"  Eval files: {evals}")
    else:
        print(f"\n=== {name} === Not started")

client.close()
