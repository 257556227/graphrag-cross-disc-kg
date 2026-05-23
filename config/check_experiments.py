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

    # List third_party directory
    stdin, stdout, stderr = client.exec_command(f'ls -la {remote_path}/third_party/')
    print("=== third_party directory ===")
    print(stdout.read().decode('utf-8', errors='replace'))

    # Check for WN18RR data
    stdin, stdout, stderr = client.exec_command('ls -la /root/autodl-tmp/graphrag2/data/ 2>/dev/null || ls -la /root/autodl-tmp/graphrag2/')
    print("\n=== data directory ===")
    print(stdout.read().decode('utf-8', errors='replace'))

    # Check for any existing results
    stdin, stdout, stderr = client.exec_command(f'find {remote_path} -name "*transh*" -o -name "*WN18RR*" -o -name "*wn18rr*" 2>/dev/null | head -30')
    print("\n=== Existing TransH/WN18RR files ===")
    print(stdout.read().decode('utf-8', errors='replace'))

    client.close()

if __name__ == "__main__":
    main()
