#!/usr/bin/env python3
"""Upload check_dims.py and run it."""
import paramiko
import io

HOST = 'connect.westc.seetacloud.com'
PORT = 47709
USER = 'root'
PASS = 'mDokHTk9WBWk'
PYTHON = '/root/autodl-tmp/conda_envs/test/bin/python'
PROJECT = '/root/autodl-tmp/graphrag2/ctwd_kge'

with open(__file__.replace('upload_check.py', 'check_dims.py'), 'r') as f:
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
sftp.putfo(bio, remotepath='/tmp/check_dims.py')
sftp.close()
print("Uploaded check_dims.py")

# Run
stdin, stdout, stderr = client.exec_command(f"{PYTHON} /tmp/check_dims.py 2>&1", timeout=60)
print(stdout.read().decode())
if stderr.read(): print("ERR:", stderr.read().decode())

client.close()