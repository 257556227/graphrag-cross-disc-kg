#!/usr/bin/env python3
"""Check GraphRAG indexing progress on remote server."""
import paramiko
import json
import sys

SSH_HOST = "connect.westc.seetacloud.com"
SSH_PORT = 47709
SSH_USER = "root"
SSH_PASS = "mDokHTk9WBWk"
REMOTE_PATH = "/root/autodl-tmp/graphrag2/openl"


def ssh_connect():
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(SSH_HOST, port=SSH_PORT, username=SSH_USER, password=SSH_PASS)
    return client


def run(client, cmd, timeout=30):
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    return stdout.read().decode('utf-8'), stderr.read().decode('utf-8')


def main():
    client = ssh_connect()

    # Process alive?
    out, _ = run(client, 'ps aux | grep "graphrag index" | grep -v grep | grep -v bash')
    running = bool(out.strip())
    print(f"GraphRAG process: {'RUNNING' if running else 'STOPPED'}")

    # Text units count
    out, _ = run(client, '/root/autodl-tmp/conda_envs/test/bin/python -c "import pandas as pd; df=pd.read_parquet(\'' + REMOTE_PATH + '/output/text_units.parquet\'); print(len(df))"')
    text_units = out.strip()
    print(f"Text units: {text_units}")

    # Cache progress (extract_graph)
    out, _ = run(client, f'ls {REMOTE_PATH}/cache/extract_graph/ 2>/dev/null | wc -l')
    cache_entries = int(out.strip() or '0')
    print(f"Extract graph cache: {cache_entries} entries")

    # Try to estimate progress
    try:
        total = int(text_units)
        if total > 0 and cache_entries > 0:
            # Each cache entry may cover multiple text units
            # Just show raw numbers
            print(f"Progress: ~{cache_entries}/{total} chunks processed")
    except ValueError:
        pass

    # Output files
    out, _ = run(client, f'ls -lh {REMOTE_PATH}/output/*.parquet 2>/dev/null')
    print(f"\nOutput files:\n{out}")

    # New artifacts?
    for f in ['entities.parquet', 'relationships.parquet', 'community_mapping.csv']:
        out, _ = run(client, f'test -f {REMOTE_PATH}/output/{f} && echo EXISTS || echo MISSING')
        status = out.strip()
        print(f"  {f}: {status}")

    # Main log tail
    out, _ = run(client, 'tail -5 /tmp/graphrag_index.log 2>/dev/null')
    print(f"\nLog tail:\n{out}")

    # GPU
    out, _ = run(client, 'nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader')
    print(f"GPU: {out.strip()}")

    # Errors?
    out, _ = run(client, f'grep -i "error\\|exception\\|failed" {REMOTE_PATH}/logs/indexing-engine.log 2>/dev/null | tail -3')
    if out.strip():
        print(f"\nErrors:\n{out[:300]}")

    client.close()

    if not running:
        # Check if completed
        out_check = run(ssh_connect(), f'test -f {REMOTE_PATH}/output/entities.parquet && echo DONE')[0]
        if 'DONE' in out_check:
            print("\n*** INDEXING COMPLETE! ***")
            print("Run scripts/prepare_agricultural_data.py to convert to SimKGC format.")


if __name__ == '__main__':
    main()
