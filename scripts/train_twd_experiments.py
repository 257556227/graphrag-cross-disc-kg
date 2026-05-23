#!/usr/bin/env python3
"""
TWD (Three-Way Decision) Experiments for C-TWD-SimKGC.

Launches training with different TWD weight (η) values for ablation.
All use community_lambda=0.1 (best from prior experiments).

Usage:
    python scripts/train_twd_experiments.py [experiment_name]

Experiment names: twd01, twd05, twd1, twd_ablation, all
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
    # Main TWD experiments with different η values
    'twd01': {
        'twd_weight': 0.1,
        'community_lambda': 0.1,
        'model_dir': 'checkpoint/wn18rr_twd_l0.1_eta0.1',
        'log_file': 'train_twd_l0.1_eta0.1.txt',
    },
    'twd05': {
        'twd_weight': 0.5,
        'community_lambda': 0.1,
        'model_dir': 'checkpoint/wn18rr_twd_l0.1_eta0.5',
        'log_file': 'train_twd_l0.1_eta0.5.txt',
    },
    'twd1': {
        'twd_weight': 1.0,
        'community_lambda': 0.1,
        'model_dir': 'checkpoint/wn18rr_twd_l0.1_eta1.0',
        'log_file': 'train_twd_l0.1_eta1.0.txt',
    },
    # Ablation: TWD only (no community loss)
    'twd_only': {
        'twd_weight': 0.1,
        'community_lambda': 0.0,
        'model_dir': 'checkpoint/wn18rr_twd_only_eta0.1',
        'log_file': 'train_twd_only_eta0.1.txt',
    },
    # Ablation: community only (no TWD) — same as λ=0.1 baseline
    'comm_only': {
        'twd_weight': 0.0,
        'community_lambda': 0.1,
        'model_dir': 'checkpoint/wn18rr_comm_only_l0.1',
        'log_file': 'train_comm_only_l0.1.txt',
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
    twd_weight = config['twd_weight']
    comm_lambda = config['community_lambda']
    model_dir = config['model_dir']
    log_file = config['log_file']

    print(f"\n=== Launching {name}: community_lambda={comm_lambda}, twd_weight={twd_weight} ===")

    # Create main script
    main_script = (
        'import sys, os\n'
        f'os.chdir("{SIMKGC_DIR}")\n'
        f'sys.path.insert(0, "{SIMKGC_DIR}")\n'
        '\n'
        'from config import args\n'
        f'args.community_lambda = {comm_lambda}\n'
        'args.community_margin = 0.1\n'
        f'args.twd_weight = {twd_weight}\n'
        '\n'
        'from logger_config import logger\n'
        'logger.info("C-TWD-SimKGC TWD experiment: community_lambda={}, twd_weight={}".format(args.community_lambda, args.twd_weight))\n'
        '\n'
        'from trainer_community import CommunityAwareTrainer\n'
        'import torch\n'
        'ngpus_per_node = torch.cuda.device_count()\n'
        'trainer = CommunityAwareTrainer(args, ngpus_per_node)\n'
        'trainer.train_loop()\n'
        'logger.info("Training complete!")\n'
    )

    sftp = client.open_sftp()
    main_name = f'main_{name}.py'
    with sftp.open(f'{SIMKGC_DIR}/{main_name}', 'w') as f:
        f.write(main_script)
    sftp.close()

    cmd = f"""
        cd {SIMKGC_DIR}
        nohup {PYTHON_PATH} {main_name} \\
            --task wn18rr \\
            --pretrained-model pretrained_models/bert-base-uncased \\
            --pooling mean \\
            --lr 5e-5 \\
            --use-link-graph \\
            --train-path data/WN18RR/train.txt.json \\
            --valid-path data/WN18RR/valid.txt.json \\
            --batch-size 32 \\
            --print-freq 20 \\
            --additive-margin 0.02 \\
            --use-amp \\
            --use-self-negative \\
            --pre-batch 0 \\
            --finetune-t \\
            --epochs 50 \\
            --workers 4 \\
            --max-to-keep 3 \\
            --model-dir {model_dir} \\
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
        elif exp_names[0] == 'twd_ablation':
            exp_names = ['twd01', 'twd_only', 'comm_only']
    else:
        print("Available experiments: twd01, twd05, twd1, twd_only, comm_only, twd_ablation, all")
        print("Usage: python train_twd_experiments.py [experiment_name]")
        return

    client = ssh_connect()
    upload_trainer(client)

    for name in exp_names:
        if name not in EXPERIMENTS:
            print(f"Unknown experiment: {name}")
            continue
        launch_experiment(client, name, EXPERIMENTS[name])

    print("\n=== All experiments launched ===")
    print("Monitor with: python scripts/check_twd_experiments.py")
    client.close()


if __name__ == '__main__':
    main()
