#!/usr/bin/env python3
"""Read all result JSONs and log files to understand full experiment status."""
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

print("=== Reading result JSON files ===")
json_files = [
    'ctwd_compex_fixed_results.json',
    'ctwd_compex_l005_results.json',
    'ctwd_compex_l005_results_fixed.json',
    'ctwd_compex_l02_results.json',
    'ctwd_compex_m05_results.json',
    'ctwd_compex_m05_results_fixed.json',
    'vanilla_compex_results.json',
]

for fname in json_files:
    path = f"{PROJECT}/logs/{fname}"
    out, err = ssh_cmd(f"cat {path}", timeout=10)
    if out and len(out.strip()) > 0:
        try:
            data = json.loads(out.strip())
            print(f"\n{fname}:")
            for k, v in data.items():
                if k != 'checkpoint_path':
                    print(f"  {k}: {v}")
        except:
            print(f"\n{fname}: (parse error) {out[:200]}")
    else:
        print(f"\n{fname}: EMPTY or no output")

print("\n=== Reading failed experiment logs ===")
failed_logs = [
    ('50ep', 'ctwd_compex_50ep_20260510_023907.log'),
    ('emb512', 'ctwd_compex_emb512_20260510_035420.log'),
    ('init2', 'ctwd_compex_init2_20260510_032740.log'),
]

for name, logfile in failed_logs:
    path = f"{PROJECT}/logs/{logfile}"
    out, err = ssh_cmd(f"cat {path}", timeout=10)
    print(f"\n--- {name} log (last 50 lines) ---")
    if out and len(out.strip()) > 10:
        lines = out.strip().split('\n')
        print('\n'.join(lines[-50:]))
    else:
        print(f"EMPTY or SHORT: '{out[:500]}'")

print("\n=== Check if 4b/5a/5b have checkpoints ===")
# 4b: init2 (20260510_032740), 5a: 50ep (20260510_023907), 5b: emb512 (20260510_035420)
out, err = ssh_cmd(f"ls -la {PROJECT}/checkpoints/ | grep -E 'init2|50ep|emb512'", timeout=10)
print(out[:500] if out else "none")

print("\n=== Full checkpoint list with timestamps ===")
out, err = ssh_cmd(f"ls -lt {PROJECT}/checkpoints/ | grep ctwd | awk '{{print $6, $7, $8, $9}}'", timeout=10)
print(out[:2000] if out else "none")