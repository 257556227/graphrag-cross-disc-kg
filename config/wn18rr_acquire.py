import paramiko
import sys
from pathlib import Path

HOST = "connect.westc.seetacloud.com"
PORT = 47709
USER = "root"
PASSWORD = "mDokHTk9WBWk"
REMOTE_BASE = "/root/autodl-tmp/graphrag2"
REMOTE_DATA = f"{REMOTE_BASE}/data/wn18rr"
REMOTE_THIRD = f"{REMOTE_BASE}/third_party"

def run(client, cmd):
    stdin, stdout, stderr = client.exec_command(cmd)
    out = stdout.read().decode('utf-8', errors='replace')
    err = stderr.read().decode('utf-8', errors='replace')
    return out, err

def main():
    print(f"Connecting to {HOST}:{PORT}...")
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=20, banner_timeout=20)

    # 1. Create directory
    print("\n=== Create directory ===")
    out, err = run(client, f"mkdir -p {REMOTE_DATA}")
    print(out)
    if err.strip():
        print("STDERR:", err)

    # 2. Download WN18RR
    print("\n=== Download WN18RR ===")
    out, err = run(client, f"cd {REMOTE_DATA} && wget -q --show-progress https://data.dgl.ai/dataset/WN18RR.zip")
    print(out)
    if err.strip():
        print("STDERR:", err)

    # 3. Unzip
    print("\n=== Unzip ===")
    out, err = run(client, f"cd {REMOTE_DATA} && unzip -o WN18RR.zip")
    print(out)
    if err.strip():
        print("STDERR:", err)

    # 4. Validate wc -l
    print("\n=== Validate line counts ===")
    out, err = run(client, f"wc -l {REMOTE_DATA}/train.txt {REMOTE_DATA}/valid.txt {REMOTE_DATA}/test.txt")
    print(out)
    if err.strip():
        print("STDERR:", err)

    # 5. Check head -3 format
    print("\n=== Head -3 train.txt ===")
    out, err = run(client, f"head -3 {REMOTE_DATA}/train.txt")
    print(out)
    if err.strip():
        print("STDERR:", err)

    # 6. Analyze third_party data loading patterns
    print("\n=== Third party listing ===")
    out, err = run(client, f"ls -la {REMOTE_THIRD}/")
    print(out)
    if err.strip():
        print("STDERR:", err)

    projects = {}
    for name in ["RAA-KGC", "SimKGC", "kg-bert"]:
        proj_path = f"{REMOTE_THIRD}/{name}"
        out, err = run(client, f"ls {proj_path}/ 2>/dev/null || echo 'NOT FOUND'")
        projects[name] = out.strip()
        print(f"\n=== {name} contents ===")
        print(out)
        if err.strip():
            print("STDERR:", err)

    # Find data loading patterns
    print("\n=== Data loading pattern search ===")
    for name in ["RAA-KGC", "SimKGC", "kg-bert"]:
        # Search for .py files that might load knowledge graph data
        out, err = run(client, f"grep -rn 'train.txt\\|WN18RR\\|wn18rr\\|load.*kg\\|load.*entity\\|load.*triplet' {REMOTE_THIRD}/{name}/ --include='*.py' 2>/dev/null | head -30")
        if out.strip():
            print(f"\n--- {name} data loading matches ---")
            print(out)
        if err.strip():
            print("STDERR:", err)

    # 7. Collect info for refre.md
    print("\n=== Collect relation types ===")
    out, err = run(client, f"cut -f2 {REMOTE_DATA}/train.txt | sort | uniq -c | sort -rn")
    print(out)
    if err.strip():
        print("STDERR:", err)

    print("\n=== Entity format samples ===")
    out, err = run(client, f"head -5 {REMOTE_DATA}/train.txt")
    print(out)
    if err.strip():
        print("STDERR:", err)

    client.close()
    print("\nDone!")

if __name__ == "__main__":
    main()
