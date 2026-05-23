#!/usr/bin/env python3
"""Upload eval_full_3134.py and run it."""
import paramiko
import io

HOST = 'connect.westc.seetacloud.com'
PORT = 47709
USER = 'root'
PASS = 'mDokHTk9WBWk'
PYTHON = '/root/autodl-tmp/conda_envs/test/bin/python'
PROJECT = '/root/autodl-tmp/graphrag2/ctwd_kge'

with open(__file__.replace('upload_full_eval.py', 'eval_full_3134.py'), 'r') as f:
    script = f.read()

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASS, timeout=15)

# Kill zombie processes
stdin, stdout, stderr = client.exec_command("pkill -9 -f 'python.*train' 2>/dev/null; pkill -9 -f 'python.*eval' 2>/dev/null; echo clean", timeout=10)
print("Killed:", stdout.read().decode().strip())

# Upload via SFTP
sftp = client.open_sftp()
bio = io.BytesIO(script.encode())
sftp.putfo(bio, remotepath='/tmp/eval_full_3134.py')
sftp.close()
print(f"Uploaded eval_full_3134.py: {len(script)} bytes")

# Run with nohup
run_cmd = f"nohup {PYTHON} /tmp/eval_full_3134.py > {PROJECT}/logs/eval_full_3134_output.log 2>&1 &"
stdin, stdout, stderr = client.exec_command(run_cmd, timeout=10)
print("Started full evaluation in background")

# Wait and check progress
import time
for i in range(60):  # 10 min max
    time.sleep(10)
    stdin, stdout, stderr = client.exec_command(f"ps aux | grep 'eval_full_3134' | grep -v grep | wc -l", timeout=10)
    running = stdout.read().decode().strip()
    stdin, stdout, stderr = client.exec_command(f"tail -5 {PROJECT}/logs/eval_full_3134_output.log 2>/dev/null", timeout=10)
    log = stdout.read().decode()
    print(f"[{i*10}s] running={running}, last: {log[:150]}")
    if running == '0' and i > 0:
        break

# Final results
stdin, stdout, stderr = client.exec_command(f"cat {PROJECT}/logs/*_full3134.json 2>/dev/null", timeout=10)
results = stdout.read().decode()
print(f"\n=== FULL TEST RESULTS (3134 triples) ===\n{results}")

client.close()