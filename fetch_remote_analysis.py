import paramiko
import json
from pathlib import Path

CONFIG_FILE = Path(__file__).parent / "servers.json"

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

    print(f"Connecting to {host}:{port}...")

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(host, port=port, username=user, password=password, timeout=30, banner_timeout=30)

    # Task 1: Read TransH code
    print("\n" + "="*60)
    print("TASK 1: Reading TransH code")
    print("="*60)
    stdin, stdout, stderr = client.exec_command(f'cat {remote_path}/third_party/transh/transh_train.py')
    transh_code = stdout.read().decode('utf-8', errors='replace')
    print(transh_code[:5000])  # Print first 5000 chars

    # Task 2: Check SimKGC config
    print("\n" + "="*60)
    print("TASK 2: SimKGC BERT Config")
    print("="*60)
    stdin, stdout, stderr = client.exec_command(f'cat {remote_path}/third_party/SimKGC/config.py')
    simkgc_config = stdout.read().decode('utf-8', errors='replace')
    print(simkgc_config)

    # Task 3: List third_party contents
    print("\n" + "="*60)
    print("TASK 3: third_party directory")
    print("="*60)
    stdin, stdout, stderr = client.exec_command(f'ls -la {remote_path}/third_party/')
    print(stdout.read().decode('utf-8', errors='replace'))

    # Task 4: Check if transh experiment exists
    print("\n" + "="*60)
    print("TASK 4: Check TransH experiment status")
    print("="*60)
    stdin, stdout, stderr = client.exec_command(f'ls -la {remote_path}/checkpoints/transh/ 2>/dev/null || echo "No transh checkpoints"')
    print(stdout.read().decode('utf-8', errors='replace'))

    stdin, stdout, stderr = client.exec_command(f'ls {remote_path}/results/ 2>/dev/null | grep transh || echo "No transh results"')
    print(stdout.read().decode('utf-8', errors='replace'))

    client.close()
    print("\nDone!")

if __name__ == "__main__":
    main()