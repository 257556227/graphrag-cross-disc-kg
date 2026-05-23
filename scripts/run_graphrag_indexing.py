#!/usr/bin/env python3
"""
GraphRAG 2.0 Indexing Script for Agricultural Data
Starts model services (Qwen3-8B + BGE-large-zh), uploads data, runs indexing.
"""
import paramiko
import json
import time
import sys
import os

SSH_HOST = "connect.westc.seetacloud.com"
SSH_PORT = 47709
SSH_USER = "root"
SSH_PASS = "mDokHTk9WBWk"
PYTHON_PATH = "/root/autodl-tmp/conda_envs/test/bin/python"
REMOTE_PATH = "/root/autodl-tmp/graphrag2"
LOCAL_DATA = "数据12/第三章数据/graphrag_input.txt"


def ssh_connect():
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(SSH_HOST, port=SSH_PORT, username=SSH_USER, password=SSH_PASS)
    return client


def run(client, cmd, timeout=60):
    print(f"\n>>> {cmd[:150]}...")
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    out = stdout.read().decode('utf-8')
    err = stderr.read().decode('utf-8')
    if out:
        print(out[-2000:] if len(out) > 2000 else out)
    if err:
        # Filter noise
        err_lines = [l for l in err.split('\n') if l.strip() and 'WARNING' not in l]
        if err_lines:
            print(f"STDERR: {'; '.join(err_lines[-5:])}")
    return out, err


def run_bg(client, cmd):
    """Run command in background via nohup."""
    bg_cmd = f"nohup {cmd} > /tmp/graphrag_service.log 2>&1 &"
    print(f"\n>>> [BG] {cmd[:150]}...")
    client.exec_command(bg_cmd, timeout=10)


def main():
    print("=== GraphRAG 2.0 Agricultural Data Indexing ===")
    client = ssh_connect()

    # Step 1: Upload data file
    print("\n--- Step 1: Upload data ---")
    sftp = client.open_sftp()
    remote_input = f"{REMOTE_PATH}/openl/input/graphrag_input.txt"
    print(f"Uploading {LOCAL_DATA} -> {remote_input} ...")
    sftp.put(LOCAL_DATA, remote_input)
    sftp.close()
    print("Upload complete.")

    # Verify
    out, _ = run(client, f"wc -c {remote_input}")
    print(f"Remote file size: {out.strip()}")

    # Step 2: Start Qwen3-8B (vLLM, port 8200)
    print("\n--- Step 2: Start Qwen3-8B ---")
    # Check if already running
    out, _ = run(client, "curl -s http://localhost:8200/v1/models 2>/dev/null | head -3")
    if 'model' in out.lower():
        print("Qwen3-8B already running!")
    else:
        # Start with vLLM
        qwen_cmd = (
            f"CUDA_VISIBLE_DEVICES=0 {PYTHON_PATH} -m vllm.entrypoints.openai.api_server "
            f"--model /root/autodl-tmp/Qwen/Qwen3-8B "
            f"--served-model-name /root/autodl-tmp/Qwen/Qwen3-8B "
            f"--port 8200 "
            f"--max-model-len 8192 "
            f"--gpu-memory-utilization 0.7 "
            f"--trust-remote-code"
        )
        run_bg(client, qwen_cmd)
        print("Waiting 30s for Qwen3-8B to load...")
        time.sleep(30)
        # Check
        out, _ = run(client, "curl -s http://localhost:8200/v1/models 2>/dev/null | head -5")
        if 'model' in out.lower():
            print("Qwen3-8B started OK!")
        else:
            print("WARNING: Qwen3-8B may not be ready yet. Check /tmp/graphrag_service.log")

    # Step 3: Start BGE-large-zh (vLLM or FastChat, port 8300)
    print("\n--- Step 3: Start BGE-large-zh ---")
    out, _ = run(client, "curl -s http://localhost:8300/v1/models 2>/dev/null | head -3")
    if 'model' in out.lower():
        print("BGE-large-zh already running!")
    else:
        # Use vLLM for embedding
        bge_cmd = (
            f"CUDA_VISIBLE_DEVICES=0 {PYTHON_PATH} -m vllm.entrypoints.openai.api_server "
            f"--model /root/autodl-tmp/BAAI/bge-large-zh-v1___5 "
            f"--served-model-name bge-large-zh-v1.5 "
            f"--port 8300 "
            f"--max-model-len 512 "
            f"--gpu-memory-utilization 0.2 "
            f"--trust-remote-code"
        )
        run_bg(client, bge_cmd)
        print("Waiting 20s for BGE-large-zh to load...")
        time.sleep(20)
        out, _ = run(client, "curl -s http://localhost:8300/v1/models 2>/dev/null | head -5")
        if 'model' in out.lower():
            print("BGE-large-zh started OK!")
        else:
            print("WARNING: BGE-large-zh may not be ready yet.")

    # Step 4: Check GPU usage
    print("\n--- Step 4: GPU status ---")
    run(client, "nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader")

    # Step 5: Prepare GraphRAG settings
    print("\n--- Step 5: Prepare GraphRAG config ---")
    # Check existing settings
    out, _ = run(client, f"cat {REMOTE_PATH}/openl/settings.yaml")

    # Update input path in settings if needed
    # GraphRAG 2.x reads from ./input/ relative to the project dir
    # We already uploaded to openl/input/graphrag_input.txt

    # Step 6: Run GraphRAG index
    print("\n--- Step 6: Run GraphRAG index ---")
    print("This will take a while (potentially hours)...")
    index_cmd = f"cd {REMOTE_PATH}/openl && {PYTHON_PATH} -m graphrag index --root . --verbose"
    run_bg(client, index_cmd)
    print("GraphRAG indexing started in background.")
    print("Monitor with: tail -f /tmp/graphrag_service.log")
    print("Or check: ps aux | grep graphrag")

    # Step 7: Initial status check
    time.sleep(10)
    print("\n--- Step 7: Initial status ---")
    run(client, "ps aux | grep graphrag | grep -v grep | head -3")
    run(client, "tail -20 /tmp/graphrag_service.log 2>/dev/null")

    print("\n=== Setup complete. GraphRAG is running in background. ===")
    print("To monitor: ssh in and run 'tail -f /tmp/graphrag_service.log'")
    print("To check output: ls -la /root/autodl-tmp/graphrag2/openl/output/")
    client.close()


if __name__ == '__main__':
    main()
