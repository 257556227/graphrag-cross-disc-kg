import paramiko
import json
from pathlib import Path
import time

CONFIG_FILE = Path(__file__).parent / "servers.json"

def load_config():
    with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
        return json.load(f)

def main():
    config = load_config()
    server = config.get("autodl-graphrag")
    host = server["host"]
    port = server["port"]
    user = server["user"]
    password = server["password"]
    remote_path = server["remote_path"]

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(host, port=port, username=user, password=password, timeout=20, banner_timeout=20)

    # Execute the TransH baseline script
    cmd = f'cd {remote_path} && /root/autodl-tmp/conda_envs/test/bin/python scripts/transh_baseline.py 2>&1'
    stdin, stdout, stderr = client.exec_command(cmd)

    # Read output in real-time
    channel = stdout.channel
    output_lines = []

    # Set timeout for receiving data
    start_time = time.time()
    timeout = 600  # 10 minutes

    while True:
        if channel.recv_ready():
            chunk = stdout.read(1024).decode('utf-8', errors='replace')
            output_lines.append(chunk)
            print(chunk, end='', flush=True)

            # Check for RESULTS_JSON line
            if 'RESULTS_JSON:' in chunk:
                # Extract results
                for line in output_lines:
                    if 'RESULTS_JSON:' in line:
                        results_str = line.split('RESULTS_JSON:')[1].strip()
                        print(f"\n\n=== EXTRACTED RESULTS ===")
                        print(results_str)
                        break
                break

        # Check timeout
        if time.time() - start_time > timeout:
            print("\n\nTIMEOUT - Killing process...")
            client.exec_command(f'pkill -f transh_baseline.py')
            break

        # Check if process finished
        if channel.exit_status_ready():
            remaining = stdout.read().decode('utf-8', errors='replace')
            if remaining:
                print(remaining, end='', flush=True)
                output_lines.append(remaining)
            break

        time.sleep(0.5)

    # Check stderr
    stderr_content = stderr.read().decode('utf-8', errors='replace')
    if stderr_content.strip():
        print(f"\n\n=== STDERR ===")
        print(stderr_content)

    client.close()

if __name__ == "__main__":
    main()
