import subprocess
result = subprocess.run(["ssh", "-p", "47709", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=60", "root@connect.westc.seetacloud.com", "df -h /root/autodl-tmp"], capture_output=True, text=True, timeout=120)
print(result.stdout)
print(result.stderr)
