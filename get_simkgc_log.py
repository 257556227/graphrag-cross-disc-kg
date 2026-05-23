#!/usr/bin/env python3
"""Get SimKGC log and results from remote."""
import paramiko, time

HOST = 'connect.westc.seetacloud.com'
PORT = 47709
USER = 'root'
PASS = 'mDokHTk9WBWk'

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

# Get the simkgc community log
print("=== SimKGC Community Log (223309) ===")
out, err = ssh_cmd('cat /root/autodl-tmp/graphrag2/ctwd_kge/logs/simkgc_community_20260510_223309.log', timeout=10)
print(out if out else f"(empty or error: {err})")

# Get the most recent simkgc log
print("\n=== Most recent simkgc log ===")
out, err = ssh_cmd('ls -t /root/autodl-tmp/graphrag2/ctwd_kge/logs/simkgc_community*.log | head -1 | xargs cat 2>/dev/null', timeout=10)
print(out if out else f"(empty or error: {err})")

# Check if any results file exists
print("\n=== All results files ===")
out, err = ssh_cmd('find /root/autodl-tmp/graphrag2/ctwd_kge/logs -name "*results*.txt" -exec echo {} \; -exec cat {} \; 2>/dev/null', timeout=10)
print(out if out else "(none)")