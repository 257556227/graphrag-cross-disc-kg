import paramiko
import json
from pathlib import Path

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

    # Check for any running processes
    stdin, stdout, stderr = client.exec_command('ps aux | grep python | grep -v grep')
    print("=== Running processes ===")
    print(stdout.read().decode('utf-8', errors='replace'))

    # Check results files
    stdin, stdout, stderr = client.exec_command(f'find {remote_path}/logs -name "*results*" -o -name "*.json" 2>/dev/null')
    print("\n=== Results files ===")
    print(stdout.read().decode('utf-8', errors='replace'))

    # Check GPU status
    stdin, stdout, stderr = client.exec_command('nvidia-smi 2>/dev/null | head -20')
    print("\n=== GPU status ===")
    print(stdout.read().decode('utf-8', errors='replace'))

    client.close()

if __name__ == "__main__":
    main()
