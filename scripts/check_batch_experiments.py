#!/usr/bin/env python3
"""Check batch size / gradient accumulation experiment progress"""
import paramiko

SSH_HOST = "connect.westc.seetacloud.com"
SSH_PORT = 47709
SSH_USER = "root"
SSH_PASS = "mDokHTk9WBWk"
SIMKGC_DIR = "/root/autodl-tmp/graphrag2/third_party/SimKGC"

EXPERIMENTS = ['bs64', 'bs128', 'bs256', 'accum32', 'accum16']

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(SSH_HOST, port=SSH_PORT, username=SSH_USER, password=SSH_PASS)

# Check GPU usage
stdin, stdout, stderr = client.exec_command('nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader', timeout=10)
gpu = stdout.read().decode('utf-8').strip()
print(f"GPU: {gpu}")

# Check λ training (still running?)
for lam in ['0.05', '0.2']:
    stdin, stdout, stderr = client.exec_command(f'tail -2 {SIMKGC_DIR}/train_ctwd_l{lam}.txt 2>/dev/null', timeout=10)
    out = stdout.read().decode('utf-8').strip()
    if out:
        print(f"\n=== λ={lam} ===")
        print(out[-200:])

    # Check for eval
    stdin, stdout, stderr = client.exec_command(f'ls {SIMKGC_DIR}/checkpoint/wn18rr_ctwd_l{lam}/eval_*.json 2>/dev/null', timeout=10)
    evals = stdout.read().decode('utf-8').strip()
    if evals:
        print(f"  Eval files: {evals}")

# Check batch experiments
for name in EXPERIMENTS:
    stdin, stdout, stderr = client.exec_command(f'tail -3 {SIMKGC_DIR}/train_{name}.txt 2>/dev/null', timeout=10)
    out = stdout.read().decode('utf-8').strip()
    if out:
        print(f"\n=== {name} ===")
        print(out[-200:])

        # Check for eval
        stdin, stdout, stderr = client.exec_command(f'ls {SIMKGC_DIR}/checkpoint/wn18rr_{name}/eval_*.json 2>/dev/null', timeout=10)
        evals = stdout.read().decode('utf-8').strip()
        if evals:
            print(f"  Eval files: {evals}")
    else:
        print(f"\n=== {name} === Not started")

client.close()
