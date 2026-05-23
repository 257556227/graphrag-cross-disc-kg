import paramiko
import json
import sys
from pathlib import Path

CONFIG_FILE = Path(__file__).parent.parent / "config" / "servers.json"

def load_config():
    with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
        return json.load(f)

def explore_remote():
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

    # 1. Find Leiden-related files
    print("=== Searching for 'leiden' in codebase ===")
    stdin, stdout, stderr = client.exec_command(f'cd {remote_path} && grep -r "leiden" --include="*.py" -l 2>/dev/null | head -20')
    output = stdout.read().decode('utf-8', errors='replace').strip()
    print(output if output else "No files with 'leiden' found")

    # 2. Find community-related files
    print("\n=== Searching for 'community' in codebase ===")
    stdin, stdout, stderr = client.exec_command(f'cd {remote_path} && grep -r "community" --include="*.py" -l 2>/dev/null | head -20')
    output = stdout.read().decode('utf-8', errors='replace').strip()
    print(output if output else "No files with 'community' found")

    # 3. List graphrag source directory
    print("\n=== GraphRAG source structure ===")
    stdin, stdout, stderr = client.exec_command(f'ls -la {remote_path}graphrag/')
    print(stdout.read().decode('utf-8', errors='replace'))

    # 4. Look for cluster/graph operations
    print("\n=== Looking for cluster or graph operations ===")
    stdin, stdout, stderr = client.exec_command(f'find {remote_path}graphrag -name "*.py" | xargs grep -l "cluster\| Leiden\|graph" 2>/dev/null | head -10')
    print(stdout.read().decode('utf-8', errors='replace').strip())

    # 5. Check index pipeline
    print("\n=== Index pipeline structure ===")
    stdin, stdout, stderr = client.exec_command(f'ls -la {remote_path}graphrag/index/ 2>/dev/null || echo "No index folder"')
    print(stdout.read().decode('utf-8', errors='replace'))

    # 6. Check docs for community detection
    print("\n=== Docs structure ===")
    stdin, stdout, stderr = client.exec_command(f'ls -la {remote_path}docs/ 2>/dev/null | head -20')
    print(stdout.read().decode('utf-8', errors='replace'))

    client.close()
    print("\nDone!")

if __name__ == "__main__":
    try:
        explore_remote()
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
