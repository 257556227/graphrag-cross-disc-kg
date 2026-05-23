import subprocess
result = subprocess.run(['ssh', '-o', 'StrictHostKeyChecking=no', '-p', '47709',
                       'root@connect.westc.seetacloud.com', 'ls /root/autodl-tmp/graphrag2/ctwd_kge/'],
                      capture_output=True, text=True, timeout=30, shell=False)
print("STDOUT:", result.stdout)
print("STDERR:", result.stderr)
print("RC:", result.returncode)