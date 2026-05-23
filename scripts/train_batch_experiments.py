#!/usr/bin/env python3
"""
Batch Size & Gradient Accumulation Experiments for C-TWD-SimKGC.

Launches multiple training runs with different batch_size / accum_steps combinations.
All use community_lambda=0.1 (best from prior experiments).

Usage:
    python scripts/train_batch_experiments.py [experiment_name]

Experiment names: bs64, bs128, bs256, accum32, accum16, all
"""
import paramiko
import sys
import os

SSH_HOST = "connect.westc.seetacloud.com"
SSH_PORT = 47709
SSH_USER = "root"
SSH_PASS = "mDokHTk9WBWk"
PYTHON_PATH = "/root/autodl-tmp/conda_envs/test/bin/python"
SIMKGC_DIR = "/root/autodl-tmp/graphrag2/third_party/SimKGC"

EXPERIMENTS = {
    # Direct larger batch sizes
    'bs64': {
        'batch_size': 64,
        'accum_steps': 1,
        'lr': 5e-5,
        'model_dir': 'checkpoint/wn18rr_bs64',
        'log_file': 'train_bs64.txt',
    },
    'bs128': {
        'batch_size': 128,
        'accum_steps': 1,
        'lr': 5e-5,
        'model_dir': 'checkpoint/wn18rr_bs128',
        'log_file': 'train_bs128.txt',
    },
    'bs256': {
        'batch_size': 256,
        'accum_steps': 1,
        'lr': 5e-5,
        'model_dir': 'checkpoint/wn18rr_bs256',
        'log_file': 'train_bs256.txt',
    },
    # Gradient accumulation to reach effective batch=1024
    'accum32': {
        'batch_size': 32,
        'accum_steps': 32,
        'lr': 5e-5,
        'model_dir': 'checkpoint/wn18rr_accum32',
        'log_file': 'train_accum32.txt',
    },
    'accum16': {
        'batch_size': 64,
        'accum_steps': 16,
        'lr': 5e-5,
        'model_dir': 'checkpoint/wn18rr_accum16',
        'log_file': 'train_accum16.txt',
    },
}


def ssh_connect():
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(SSH_HOST, port=SSH_PORT, username=SSH_USER, password=SSH_PASS)
    return client


def upload_trainer(client):
    sftp = client.open_sftp()
    local_trainer = os.path.join(os.path.dirname(__file__), 'ctwd_simkgc_trainer.py')
    remote_trainer = f'{SIMKGC_DIR}/trainer_community.py'
    sftp.put(local_trainer, remote_trainer)
    print(f"Uploaded trainer: {local_trainer} -> {remote_trainer}")
    sftp.close()


def launch_experiment(client, name, config):
    bs = config['batch_size']
    accum = config['accum_steps']
    lr = config['lr']
    model_dir = config['model_dir']
    log_file = config['log_file']
    effective_bs = bs * accum

    print(f"\n=== Launching {name}: batch_size={bs}, accum_steps={accum}, effective_batch={effective_bs} ===")

    # Create main script
    main_script = f'''
import sys, os
os.chdir("{SIMKGC_DIR}")
sys.path.insert(0, "{SIMKGC_DIR}")

from config import args
args.community_lambda = 0.1
args.community_margin = 0.1
args.accum_steps = {accum}

from logger_config import logger
logger.info(f"C-TWD-SimKGC batch experiment: batch_size={bs}, accum_steps={accum}, effective_batch={effective_bs}")

from trainer_community import CommunityAwareTrainer
import torch
ngpus_per_node = torch.cuda.device_count()
trainer = CommunityAwareTrainer(args, ngpus_per_node)
trainer.train_loop()
logger.info("Training complete!")
'''

    sftp = client.open_sftp()
    main_name = f'main_{name}.py'
    with sftp.open(f'{SIMKGC_DIR}/{main_name}', 'w') as f:
        f.write(main_script)
    sftp.close()

    cmd = f"""
        cd {SIMKGC_DIR}
        nohup {PYTHON_PATH} {main_name} \
            --task wn18rr \
            --pretrained-model pretrained_models/bert-base-uncased \
            --pooling mean \
            --lr {lr} \
            --use-link-graph \
            --train-path data/WN18RR/train.txt.json \
            --valid-path data/WN18RR/valid.txt.json \
            --batch-size {bs} \
            --print-freq 20 \
            --additive-margin 0.02 \
            --use-amp \
            --use-self-negative \
            --pre-batch 0 \
            --finetune-t \
            --epochs 50 \
            --workers 4 \
            --max-to-keep 3 \
            --model-dir {model_dir} \
            > {log_file} 2>&1 &

        echo "Training started, PID: $!"
        sleep 5
        tail -5 {log_file}
    """

    stdin, stdout, stderr = client.exec_command(cmd, timeout=30)
    out = stdout.read().decode('utf-8')
    err = stderr.read().decode('utf-8')
    print(out[:500])
    if err:
        print(f"STDERR: {err[:300]}")

    return True


def main():
    if len(sys.argv) > 1:
        exp_names = [sys.argv[1]]
        if exp_names[0] == 'all':
            exp_names = list(EXPERIMENTS.keys())
    else:
        print("Available experiments: bs64, bs128, bs256, accum32, accum16, all")
        print("Usage: python train_batch_experiments.py [experiment_name]")
        return

    client = ssh_connect()
    upload_trainer(client)

    for name in exp_names:
        if name not in EXPERIMENTS:
            print(f"Unknown experiment: {name}")
            continue
        launch_experiment(client, name, EXPERIMENTS[name])

    print("\n=== All experiments launched ===")
    print("Monitor with: python scripts/check_batch_experiments.py")
    client.close()


if __name__ == '__main__':
    main()
