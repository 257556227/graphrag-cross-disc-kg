#!/usr/bin/env python3
"""Check what models are available in the remote codebase."""
import paramiko

HOST = 'connect.westc.seetacloud.com'
PORT = 47709
USER = 'root'
PASS = 'mDokHTk9WBWk'
PYTHON = '/root/autodl-tmp/conda_envs/test/bin/python'

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASS, timeout=15)

# Check models __init__
stdin, stdout, stderr = client.exec_command(f"cat /root/autodl-tmp/graphrag2/ctwd_kge/models/__init__.py", timeout=10)
print("models/__init__.py:")
print(stdout.read().decode()[:3000])

# Check which models exist
stdin, stdout, stderr = client.exec_command("ls /root/autodl-tmp/graphrag2/ctwd_kge/models/", timeout=10)
print("\nmodels/ directory:")
print(stdout.read().decode()[:2000])

client.close()