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

    # Check recent logs
    stdin, stdout, stderr = client.exec_command(f'cat {remote_path}/logs/transh_baseline_20260512_011118.log')
    print("=== transh_baseline log ===")
    print(stdout.read().decode('utf-8', errors='replace'))

    # List all logs
    stdin, stdout, stderr = client.exec_command(f'ls -la {remote_path}/logs/')
    print("\n=== All logs ===")
    print(stdout.read().decode('utf-8', errors='replace'))

    client.close()

if __name__ == "__main__":
    main()
