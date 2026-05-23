import paramiko
import sys

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('connect.westc.seetacloud.com', port=47709, username='root', password='mDokHTk9WBWk', timeout=10)

# Get list of checkpoints from May 9-10
cmd = 'ls -lt /root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/'
stdin, stdout, stderr = client.exec_command(cmd, timeout=10)
output = stdout.read().decode()
print(output[:3000])

client.close()