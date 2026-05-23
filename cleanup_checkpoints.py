#!/usr/bin/env python3
"""Remove old checkpoints to free disk space."""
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

print("=== Cleaning Up Checkpoints ===")

# Keep only best simkgc_baseline checkpoint (epoch15), remove others
print("Removing old simkgc_baseline checkpoints (keeping epoch15 only)...")
out, err = ssh_cmd("cd /root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/simkgc_baseline && ls -la *.pt 2>/dev/null", timeout=10)
print(f"Before cleanup: {out}")

# Remove epoch5 and epoch10
out, err = ssh_cmd("rm -f /root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/simkgc_baseline/checkpoint_epoch5.pt /root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/simkgc_baseline/checkpoint_epoch10.pt 2>/dev/null; echo done", timeout=30)
print(f"Removed epoch5 and epoch10: {out}")

# Check space freed
print("\nChecking disk space now:")
out, err = ssh_cmd("df -h /root/autodl-tmp", timeout=10)
print(out)

# If still tight, remove other old checkpoints
out, err = ssh_cmd("du -sh /root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/*/ 2>/dev/null", timeout=10)
print(f"\nCheckpoint directories:\n{out}")