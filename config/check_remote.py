import paramiko
import json
import sys
from pathlib import Path

CONFIG_FILE = Path(__file__).parent / "servers.json"

def load_config():
    with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
        return json.load(f)

def main():
    config = load_config()
    server = config.get("autodl-graphrag")
    if not server:
        print("Server 'autodl-graphrag' not found in config")
        sys.exit(1)

    host = server["host"]
    port = server["port"]
    user = server["user"]
    password = server["password"]
    remote_path = server["remote_path"]

    print(f"Connecting to {host}:{port}...")

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(host, port=port, username=user, password=password, timeout=20, banner_timeout=20)

    # 1. Directory contents
    print("\n=== Remote directory contents ===")
    stdin, stdout, stderr = client.exec_command(f'ls -la {remote_path}')
    print(stdout.read().decode('utf-8', errors='replace'))
    if stderr.read().decode('utf-8', errors='replace').strip():
        print("STDERR:", stderr.read().decode('utf-8', errors='replace'))

    # 2. Disk space
    print("\n=== Disk space ===")
    stdin, stdout, stderr = client.exec_command('df -h /root/autodl-tmp/')
    print(stdout.read().decode('utf-8', errors='replace'))

    # 3. GPU info
    print("\n=== GPU Info ===")
    stdin, stdout, stderr = client.exec_command('nvidia-smi 2>/dev/null || echo "nvidia-smi not available"')
    print(stdout.read().decode('utf-8', errors='replace'))

    # 4. Git log
    print("\n=== Git log ===")
    stdin, stdout, stderr = client.exec_command(f'cd {remote_path} && git log --oneline -10 2>/dev/null || echo "Not a git repo or no commits"')
    print(stdout.read().decode('utf-8', errors='replace'))

    # 5. Git status
    print("\n=== Git status ===")
    stdin, stdout, stderr = client.exec_command(f'cd {remote_path} && git status 2>/dev/null || echo "Not a git repo"')
    print(stdout.read().decode('utf-8', errors='replace'))

    # 6. Python environment
    print("\n=== Python environment ===")
    stdin, stdout, stderr = client.exec_command('python3 --version && pip list 2>/dev/null | grep -E "torch|transformers|graphrag|vllm" || echo "Packages not found"')
    print(stdout.read().decode('utf-8', errors='replace'))

    client.close()
    print("\nDone!")

if __name__ == "__main__":
    main()
