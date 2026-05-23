#!/usr/bin/env python3
"""Upload eval_quick.py to remote via SFTP and run it."""
import paramiko
import io

HOST = 'connect.westc.seetacloud.com'
PORT = 47709
USER = 'root'
PASS = 'mDokHTk9WBWk'
PYTHON = '/root/autodl-tmp/conda_envs/test/bin/python'
PROJECT = '/root/autodl-tmp/graphrag2/ctwd_kge'

# Read local script
with open(__file__.replace('upload_eval_quick.py', 'eval_quick.py'), 'r') as f:
    script = f.read()

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASS, timeout=15)

# Kill zombie processes
stdin, stdout, stderr = client.exec_command("pkill -9 -f 'python.*train' 2>/dev/null; pkill -9 -f 'python.*eval' 2>/dev/null; echo clean", timeout=10)
print("Killed zombies:", stdout.read().decode().strip())

# Use SFTP for direct file upload with BytesIO
sftp = client.open_sftp()
remote_path = '/tmp/eq.py'
bio = io.BytesIO(script.encode())
sftp.putfo(bio, remotepath=remote_path)
sftp.close()
print(f"Uploaded via SFTP: {len(script)} bytes")

# Verify
stdin, stdout, stderr = client.exec_command(f"{PYTHON} -c \"import os; print(os.path.getsize('/tmp/eq.py'))\"", timeout=10)
size = stdout.read().decode().strip()
print(f"Remote file size: {size}")

# Run with nohup
run_cmd = f"nohup {PYTHON} /tmp/eq.py > {PROJECT}/logs/eval_500_output.log 2>&1 &"
stdin, stdout, stderr = client.exec_command(run_cmd, timeout=10)
print("Started evaluation in background")

# Wait and check progress
import time
for i in range(30):  # 5 min max
    time.sleep(10)
    stdin, stdout, stderr = client.exec_command(f"ps aux | grep 'eq.py' | grep -v grep | wc -l", timeout=10)
    running = stdout.read().decode().strip()
    stdin, stdout, stderr = client.exec_command(f"tail -3 {PROJECT}/logs/eval_500_output.log 2>/dev/null", timeout=10)
    log = stdout.read().decode()
    print(f"[{i*10}s] running={running}, log: {log[:200]}")
    if running == '0' and i > 0:
        break

# Final results
stdin, stdout, stderr = client.exec_command(f"cat {PROJECT}/logs/*_500.json 2>/dev/null", timeout=10)
results = stdout.read().decode()
print(f"\n=== Results ===\n{results[:5000]}")

client.close()