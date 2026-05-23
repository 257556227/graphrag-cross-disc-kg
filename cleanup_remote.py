#!/usr/bin/env python3
"""Clean up disk space on remote server aggressively."""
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

print("=== Disk Space Cleanup (Aggressive) ===")

# Check what's taking space
print("\nFinding large files...")
out, err = ssh_cmd("find /root/autodl-tmp -type f -size +100M 2>/dev/null | head -20", timeout=30)
print(f"Files >100MB:\n{out}")

out, err = ssh_cmd("du -sh /root/autodl-tmp/graphrag2/* 2>/dev/null | sort -rh | head -10", timeout=30)
print(f"\nDirectories:\n{out}")

# Remove ALL checkpoints
print("\nRemoving ALL checkpoints...")
out, err = ssh_cmd("rm -rf /root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/* 2>/dev/null; echo done", timeout=30)
print(out)

# Remove old npz files
print("\nRemoving old npz files...")
out, err = ssh_cmd("find /root/autodl-tmp -name '*.npz' -delete 2>/dev/null; echo done", timeout=30)
print(out)

# Remove temp python files
print("\nRemoving temp files...")
out, err = ssh_cmd("rm -rf /tmp/*.py 2>/dev/null; rm -f /tmp/*.pt 2>/dev/null; rm -f /tmp/*.npz 2>/dev/null; echo done", timeout=30)
print(out)

# Check disk again
print("\nDisk space after cleanup:")
out, err = ssh_cmd("df -h /root/autodl-tmp", timeout=10)
print(out)