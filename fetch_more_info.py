import paramiko
import json
from pathlib import Path

def load_config():
    config_file = Path(__file__).parent / "config" / "servers.json"
    with open(config_file, 'r', encoding='utf-8') as f:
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
    client.connect(host, port=port, username=user, password=password, timeout=30, banner_timeout=30)

    # Check transh directory
    print("="*60)
    print("TRANSH DIRECTORY CONTENTS")
    print("="*60)
    stdin, stdout, stderr = client.exec_command(f'ls -la {remote_path}/third_party/transh/')
    print(stdout.read().decode('utf-8', errors='replace'))

    # Get all files in transh
    print("\n" + "="*60)
    print("ALL FILES IN TRANSH")
    print("="*60)
    stdin, stdout, stderr = client.exec_command(f'find {remote_path}/third_party/transh/ -type f')
    print(stdout.read().decode('utf-8', errors='replace'))

    # Check if there's a benchmark-ready transh in another location
    print("\n" + "="*60)
    print("SEARCHING FOR TRANSH BENCHMARK CODE")
    print("="*60)
    stdin, stdout, stderr = client.exec_command(f'find {remote_path} -name "*transh*" -type f 2>/dev/null | head -20')
    print(stdout.read().decode('utf-8', errors='replace'))

    # Check available results directory
    print("\n" + "="*60)
    print("RESULTS DIRECTORY")
    print("="*60)
    stdin, stdout, stderr = client.exec_command(f'ls -la {remote_path}/results/ 2>/dev/null || echo "No results dir"')
    print(stdout.read().decode('utf-8', errors='replace'))

    # Check checkpoints directory
    print("\n" + "="*60)
    print("CHECKPOINTS DIRECTORY")
    print("="*60)
    stdin, stdout, stderr = client.exec_command(f'ls -la {remote_path}/checkpoints/ 2>/dev/null || echo "No checkpoints dir"')
    print(stdout.read().decode('utf-8', errors='replace'))

    client.close()
    print("\nDone!")

if __name__ == "__main__":
    main()