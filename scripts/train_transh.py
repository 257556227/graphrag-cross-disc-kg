#!/usr/bin/env python3
"""
Upload and run TransH baseline training on remote server.
Usage: python scripts/train_transh.py [--epochs 15] [--dim 256]
"""
import paramiko
import os
import sys

SSH_HOST = "connect.westc.seetacloud.com"
SSH_PORT = 47709
SSH_USER = "root"
SSH_PASS = "mDokHTk9WBWk"
PYTHON_PATH = "/root/autodl-tmp/conda_envs/test/bin/python"
REMOTE_DIR = "/root/autodl-tmp/graphrag2/ctwd_kge"
DATA_DIR = "/root/autodl-tmp/graphrag2/third_party/SimKGC/data/WN18RR"


def ssh_connect():
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(SSH_HOST, port=SSH_PORT, username=SSH_USER, password=SSH_PASS)
    return client


def main():
    epochs = 15
    dim = 256
    if len(sys.argv) > 1:
        epochs = int(sys.argv[1])
    if len(sys.argv) > 2:
        dim = int(sys.argv[2])

    print(f"=== TransH Training (epochs={epochs}, dim={dim}) ===")

    client = ssh_connect()

    # Upload TransH model script
    print("Uploading TransH model...")
    sftp = client.open_sftp()
    local_path = os.path.join(os.path.dirname(__file__), 'transh_model.py')
    remote_path = f'{REMOTE_DIR}/transh_model.py'
    sftp.put(local_path, remote_path)
    sftp.close()
    print(f"Uploaded: {local_path} -> {remote_path}")

    # Run training
    print(f"\nStarting TransH training...")
    cmd = f"""
        cd {REMOTE_DIR}
        nohup {PYTHON_PATH} transh_model.py \\
            --data-dir {DATA_DIR} \\
            --epochs {epochs} \\
            --dim {dim} \\
            --lr 0.001 \\
            --margin 1.0 \\
            --batch-size 512 \\
            --eval-every 5 \\
            --model-dir checkpoint/transh \\
            > train_transh.txt 2>&1 &

        echo "TransH training started, PID: $!"
        sleep 5
        tail -10 train_transh.txt
    """

    stdin, stdout, stderr = client.exec_command(cmd, timeout=30)
    out = stdout.read().decode('utf-8')
    err = stderr.read().decode('utf-8')
    print(out[:500])
    if err:
        print(f"STDERR: {err[:300]}")

    print(f"\n=== TransH training launched ===")
    print(f"Log: {REMOTE_DIR}/train_transh.txt")
    print(f"Checkpoint: {REMOTE_DIR}/checkpoint/transh/")
    print(f"Monitor: tail -f {REMOTE_DIR}/train_transh.txt")

    client.close()


if __name__ == '__main__':
    main()
