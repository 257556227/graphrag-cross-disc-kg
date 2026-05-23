import paramiko
import time
import sys

# Connection details
host = 'connect.westc.seetacloud.com'
port = 47709
username = 'root'
password = 'mDokHTk9WBWk'

# Command to run
command = 'cd /root/autodl-tmp/graphrag2/ctwd_kge && ulimit -n 65535 && /root/autodl-tmp/conda_envs/test/bin/python scripts/train_baselines.py 2>&1'

# Create SSH client
client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

print(f"Connecting to {host}:{port}...")
client.connect(host, port=port, username=username, password=password)
print("Connected.")

# Execute command
print("Executing command...")
stdin, stdout, stderr = client.exec_command(command)

# Read output with timeout
output_lines = []
start_time = time.time()
timeout = 600  # 10 minutes

while True:
    # Check if there's output available
    if stdout.channel.recv_ready():
        chunk = stdout.channel.recv(4096).decode('utf-8', errors='replace')
        output_lines.append(chunk)
        print(chunk, end='', flush=True)

    if stderr.channel.recv_ready():
        chunk = stderr.channel.recv(4096).decode('utf-8', errors='replace')
        output_lines.append(chunk)
        print(chunk, end='', flush=True)

    # Check if process has finished
    if stdout.channel.exit_status_ready() and stderr.channel.exit_status_ready():
        # Get any remaining output
        time.sleep(0.5)
        while stdout.channel.recv_ready():
            chunk = stdout.channel.recv(4096).decode('utf-8', errors='replace')
            output_lines.append(chunk)
            print(chunk, end='', flush=True)
        while stderr.channel.recv_ready():
            chunk = stderr.channel.recv(4096).decode('utf-8', errors='replace')
            output_lines.append(chunk)
            print(chunk, end='', flush=True)
        break

    # Check timeout
    elapsed = time.time() - start_time
    if elapsed >= timeout:
        print(f"\n\n=== TIMEOUT ({timeout}s) reached. Output so far: ===\n")
        break

    time.sleep(0.1)

elapsed = time.time() - start_time
print(f"\n\n=== Command completed in {elapsed:.1f}s ===")
print(f"Total output lines: {len(output_lines)}")

client.close()