#!/usr/bin/env python3
"""Get final SimKGC community results."""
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
    time.sleep(3)
    out = stdout.read().decode()
    err = stderr.read().decode()
    client.close()
    return out, err

# Check if process is still running
out, err = ssh_cmd("ps aux | grep run_simkgc | grep -v grep", timeout=10)
print("SimKGC Process:", out if out else "(finished)")

# Check results file
out, err = ssh_cmd("cat /root/autodl-tmp/graphrag2/ctwd_kge/logs/results_simkgc_community.txt 2>/dev/null", timeout=10)
if out.strip():
    print("\n" + "="*60)
    print("SimKGC Community Results:")
    print(out)
    print("="*60)
else:
    print("Results file not found yet")

# Check latest log
out, err = ssh_cmd("cat /root/autodl-tmp/graphrag2/ctwd_kge/logs/simkgc_20260510_224906.log 2>/dev/null", timeout=10)
print("\nLog content:")
print(out if out else "(empty)")

# Check if there's any other recent log with results
out, err = ssh_cmd("ls -lt /root/autodl-tmp/graphrag2/ctwd_kge/logs/simkgc*.log 2>/dev/null", timeout=10)
print("\nSimKGC log files:")
print(out)