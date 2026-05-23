#!/usr/bin/env python3
"""
C-TWD-SimKGC Training Script
Uploads modified trainer to remote and runs training with community-aware auxiliary loss.
Usage: python train_ctwd_simkgc.py [community_lambda]
"""
import paramiko
import sys
import os
import base64

SSH_HOST = "connect.westc.seetacloud.com"
SSH_PORT = 47709
SSH_USER = "root"
SSH_PASS = "mDokHTk9WBWk"
PYTHON_PATH = "/root/autodl-tmp/conda_envs/test/bin/python"
SIMKGC_DIR = "/root/autodl-tmp/graphrag2/third_party/SimKGC"


def ssh_connect():
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(SSH_HOST, port=SSH_PORT, username=SSH_USER, password=SSH_PASS)
    return client


def run_command(client, cmd, timeout=600):
    print(f"\n>>> {cmd[:200]}...")
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    out = stdout.read().decode('utf-8')
    err = stderr.read().decode('utf-8')
    print(out[-3000:] if len(out) > 3000 else out)
    if err:
        print(f"STDERR: {err[-1000:]}")
    return out, err


def main():
    community_lambda = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
    print(f"=== C-TWD-SimKGC Training (community_lambda={community_lambda}) ===")

    client = ssh_connect()

    # Step 1: Upload modified trainer
    print("\n=== Step 1: Upload modified trainer ===")
    sftp = client.open_sftp()

    local_trainer = os.path.join(os.path.dirname(__file__), 'ctwd_simkgc_trainer.py')
    remote_trainer = f'{SIMKGC_DIR}/trainer_community.py'
    sftp.put(local_trainer, remote_trainer)
    print(f"Uploaded trainer: {local_trainer} -> {remote_trainer}")

    sftp.close()

    # Step 2: Create main script that uses community trainer
    print("\n=== Step 2: Create main script ===")
    main_script = f'''
import sys
import os
os.chdir("{SIMKGC_DIR}")
sys.path.insert(0, "{SIMKGC_DIR}")

from config import args

# Add community_lambda to args
args.community_lambda = {community_lambda}
args.community_margin = 0.1

from logger_config import logger
logger.info(f"C-TWD-SimKGC Training: community_lambda={{args.community_lambda}}")

from trainer_community import CommunityAwareTrainer

import torch
ngpus_per_node = torch.cuda.device_count()
logger.info(f"Using {{ngpus_per_node}} GPU(s)")

trainer = CommunityAwareTrainer(args, ngpus_per_node)
trainer.train_loop()
logger.info("Training complete!")
'''

    sftp = client.open_sftp()
    with sftp.open(f'{SIMKGC_DIR}/main_community.py', 'w') as f:
        f.write(main_script)
    sftp.close()
    print("Created main_community.py")

    # Step 3: Run training
    print(f"\n=== Step 3: Training (lambda={community_lambda}, 50 epochs) ===")
    out, err = run_command(client, f"""
        cd {SIMKGC_DIR}
        nohup {PYTHON_PATH} main_community.py \
            --task wn18rr \
            --pretrained-model pretrained_models/bert-base-uncased \
            --pooling mean \
            --lr 5e-5 \
            --use-link-graph \
            --train-path data/WN18RR/train.txt.json \
            --valid-path data/WN18RR/valid.txt.json \
            --batch-size 32 \
            --print-freq 20 \
            --additive-margin 0.02 \
            --use-amp \
            --use-self-negative \
            --pre-batch 0 \
            --finetune-t \
            --epochs 50 \
            --workers 4 \
            --max-to-keep 3 \
            --model-dir checkpoint/wn18rr_ctwd_l{community_lambda} \
            > train_ctwd_l{community_lambda}.txt 2>&1 &

        echo "Training started in background, PID: $!"
        sleep 5
        tail -10 train_ctwd_l{community_lambda}.txt
    """, timeout=60)

    print("\n=== Training launched ===")
    print(f"Log: train_ctwd_l{community_lambda}.txt")
    print(f"Checkpoint: checkpoint/wn18rr_ctwd_l{community_lambda}/")

    client.close()


if __name__ == '__main__':
    main()
