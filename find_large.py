#!/usr/bin/env python3
"""Find what's using disk space on remote."""
import paramiko, time

HOST = 'connect.westc.seetacloud.com'
PORT = 47709
USER = 'root'
PASS = 'mDokHTk9WBWk'

def ssh_cmd(cmd, timeout=60):
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(HOST, port=PORT, username=USER, password=PASS, timeout=15)
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    time.sleep(3)
    out = stdout.read().decode()
    err = stderr.read().decode()
    client.close()
    return out, err

print("=== Finding large files/directories ===")

# Find largest directories
print("Top 20 largest directories in /root/autodl-tmp:")
out, err = ssh_cmd("du -h /root/autodl-tmp 2>/dev/null | sort -rh | head -20", timeout=120)
print(out if out else err)

# Check specific large paths
print("\nChecking /root/autodl-tmp/graphrag2 size:")
out, err = ssh_cmd("du -sh /root/autodl-tmp/graphrag2 2>/dev/null", timeout=60)
print(out)

# Check for large files
print("\nLargest files (>100M):")
out, err = ssh_cmd("find /root/autodl-tmp -type f -size +100M -exec ls -lh {} \\; 2>/dev/null | sort -k5 -rh | head -20", timeout=120)
print(out if out else err)

# Check what's in the ctwd_kge directory
print("\nCTWD KGE directory breakdown:")
out, err = ssh_cmd("du -sh /root/autodl-tmp/graphrag2/ctwd_kge/* 2>/dev/null | sort -rh | head -10", timeout=60)
print(out)