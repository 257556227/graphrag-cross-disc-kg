#!/usr/bin/env python3
"""Kill zombie processes and check what experiments actually completed."""
import paramiko
import json
import time

HOST = 'connect.westc.seetacloud.com'
PORT = 47709
USER = 'root'
PASS = 'mDokHTk9WBWk'
PROJECT = '/root/autodl-tmp/graphrag2/ctwd_kge'
PYTHON = '/root/autodl-tmp/conda_envs/test/bin/python'

def ssh_cmd(cmd, timeout=30):
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(HOST, port=PORT, username=USER, password=PASS, timeout=15)
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    time.sleep(1)
    out = stdout.read().decode()
    err = stderr.read().decode()
    client.close()
    return out, err

print("=== Killing zombie processes ===")
out, err = ssh_cmd("kill -9 866 867 925 2>/dev/null; ps aux | grep python | grep -v grep | awk '{print $2}'", timeout=10)
print(f"After kill: {out.strip()}")

print("\n=== Checking what actually completed ===")
# Check timestamps - training completes at these times:
# m05: May 10 02:33
# l005: May 10 02:33
# l02: May 10 03:34 (finished)
# fixed_4a: May 10 03:08 (finished)

# The failed ones (4b, 5a, 5b) show "training done" but no checkpoint saved after evaluation crashed
# Let's check if there's evaluation output for each

results = {}

# Check for l005 result
out, err = ssh_cmd(f"ls {PROJECT}/logs/exp_3b*.json 2>/dev/null || echo 'no exp_3b json'", timeout=10)
print(f"exp_3b json: {out.strip()}")

# Let's directly evaluate the 4 checkpoint files we have results for
# and then try to evaluate the ones that crashed (4b, 5a, 5b) if checkpoints exist

print("\n=== Creating direct evaluation scripts ===")

# For experiments that completed but evaluation was slow - evaluate remaining checkpoints
eval_script = '''cat > /tmp/eval_existing.py << 'EVALEOF'
import sys, torch, json, time, logging
sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
logger = logging.getLogger('eval')

device = torch.device('cuda')

# Import the correct model
from models.ctwd_compex_fixed import C_TWD_CompEx

# Load data
from data.loaders import create_dataloaders
_, _, test_loader = create_dataloaders(
    '/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
test_dataset = test_loader.dataset

from evaluation.evaluate import evaluate_filtered

def eval_checkpoint(name, ckpt_path):
    logger.info(f"Evaluating {name}: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    logger.info(f"  val_loss={ckpt.get('val_loss', 'N/A')}, alpha={ckpt.get('alpha', 'N/A'):.4f}, beta={ckpt.get('beta', 'N/A'):.4f}")

    model = C_TWD_CompEx(
        num_entities=test_dataset.num_entities,
        num_relations=test_dataset.num_relations,
        embedding_dim=256,
        margin=1.0,
        lambda_community=0.05,
        alpha_logit_init=-2.0,
        beta_logit_init=-2.0
    ).to(device)
    model.load_state_dict(ckpt['model_state_dict'])

    # Evaluate on full test set
    t1 = time.time()
    mrr, h1, h3, h10 = evaluate_filtered(model, test_dataset.test_triples,
                                         test_dataset.all_triples_set, test_dataset.num_entities)
    elapsed = time.time() - t1
    logger.info(f"  Results - MRR: {mrr:.4f}, Hits@1: {h1:.4f}, Hits@3: {h3:.4f}, Hits@10: {h10:.4f} ({elapsed:.0f}s)")

    results = {
        'name': name, 'MRR': float(mrr), 'Hits@1': float(h1),
        'Hits@3': float(h3), 'Hits@10': float(h10),
        'checkpoint': ckpt_path, 'eval_time_s': elapsed
    }
    with open(f'/root/autodl-tmp/graphrag2/ctwd_kge/logs/{name}_result.json', 'w') as f:
        json.dump(results, f, indent=2)
    return mrr

# Evaluate the 4 completed checkpoints
checkpoints = [
    ('ctwd_compex_m05', '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_compex_m05_20260510_020655.pt'),
    ('ctwd_compex_l005', '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_compex_l005_20260510_020656.pt'),
    ('ctwd_compex_l02', '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_compex_l02_20260510_030220.pt'),
    ('ctwd_compex_fixed_4a', '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_compex_fixed_20260510_023906.pt'),
    ('ctwd_compex_old_8ep', '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_compex_fixed_20260509_200619.pt'),
]

for name, path in checkpoints:
    try:
        eval_checkpoint(name, path)
    except Exception as e:
        logger.error(f"  Failed: {e}")

print("All evaluations complete")
EVALEOF
'''
out, err = ssh_cmd(eval_script, timeout=30)
print(out[:500] if out else "")
print(err[:500] if err else "")

print("\n=== Running evaluation (will take ~10-15 min) ===")
# This will take a while since evaluate_filtered is slow
out, err = ssh_cmd(f"{PYTHON} /tmp/eval_existing.py 2>&1", timeout=900)
print(out[-3000:] if out else "")
print(err[-1000:] if err else "")