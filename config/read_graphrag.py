import paramiko
import json
import sys
from pathlib import Path

CONFIG_FILE = Path(__file__).parent.parent / "config" / "servers.json"

def load_config():
    with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
        return json.load(f)

def read_remote_file(client, remote_path):
    stdin, stdout, stderr = client.exec_command(f'cat {remote_path}')
    return stdout.read().decode('utf-8', errors='replace')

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

    # 1. Read cluster_graph.py (contains Leiden)
    print("=== graphrag/index/operations/cluster_graph.py ===")
    content = read_remote_file(client, f'{remote_path}graphrag/index/operations/cluster_graph.py')
    print(content)

    # 2. Read community_report.py
    print("\n\n=== graphrag/data_model/community_report.py ===")
    content = read_remote_file(client, f'{remote_path}graphrag/data_model/community_report.py')
    print(content)

    # 3. Read community.py
    print("\n\n=== graphrag/data_model/community.py ===")
    content = read_remote_file(client, f'{remote_path}graphrag/data_model/community.py')
    print(content)

    # 4. Check index operations list
    print("\n\n=== graphrag/index/operations/ ===")
    stdin, stdout, stderr = client.exec_command(f'ls -la {remote_path}graphrag/index/operations/')
    print(stdout.read().decode('utf-8', errors='replace'))

    # 5. Check workflows for community reporting
    print("\n\n=== graphrag/index/workflows/ ===")
    stdin, stdout, stderr = client.exec_command(f'ls -la {remote_path}graphrag/index/workflows/ 2>/dev/null || echo "No workflows folder"')
    print(stdout.read().decode('utf-8', errors='replace'))

    client.close()

if __name__ == "__main__":
    main()
