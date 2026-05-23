#!/usr/bin/env python3
"""Check remote server status for SimKGC experiment."""
import paramiko, time

HOST = 'connect.westc.seetacloud.com'
PORT = 47709
USER = 'root'
PASS = 'mDokHTk9WBWk'
PROJECT = '/root/autodl-tmp/graphrag2/ctwd_kge'
PYTHON = '/root/autodl-tmp/conda_envs/test/bin/python'

def ssh_cmd(cmd, timeout=30):
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(HOST, port=PORT, username=USER, password=PASS, timeout=15)
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    time.sleep(2)
    out = stdout.read().decode()
    err = stderr.read().decode()
    client.close()
    return out, err

print("Checking remote server status...")
print("="*60)

# Check processes
out, err = ssh_cmd("ps aux | grep python | grep -v grep | head -10", timeout=10)
print("Running Python processes:")
print(out if out else "(none)")

# Check log files
out, err = ssh_cmd("ls -lt /root/autodl-tmp/graphrag2/ctwd_kge/logs/*.log 2>/dev/null | head -10", timeout=10)
print("\nLog files:")
print(out if out else "(none)")

# Check script files
out, err = ssh_cmd("ls -la /root/autodl-tmp/graphrag2/ctwd_kge/scripts/", timeout=10)
print("\nScripts directory:")
print(out if out else "(none)")

# Check results file
out, err = ssh_cmd("cat /root/autodl-tmp/graphrag2/ctwd_kge/logs/results_simkgc_community.txt 2>/dev/null", timeout=10)
print("\nResults file:")
print(out if out else "(not found)")

# Check last lines of most recent log
out, err = ssh_cmd("ls -t /root/autodl-tmp/graphrag2/ctwd_kge/logs/*.log 2>/dev/null | head -1 | xargs tail -30 2>/dev/null", timeout=15)
print("\nLast 30 lines of most recent log:")
print(out if out else "(none)")

print("="*60)