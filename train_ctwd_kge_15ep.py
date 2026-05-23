#!/usr/bin/env python3
"""Train C-TWD-KGE (TransE base) for 15 epochs - the proper baseline comparison.

Earlier evaluation showed C-TWD-KGE had MRR=0.059 on full test, but that was from
a checkpoint trained with different settings. This run uses proper 15 epochs
with lambda_community=0.1, matching the TransE+community loss configuration.
"""
import paramiko
import time
import json

HOST = 'connect.westc.seetacloud.com'
PORT = 47709
USER = 'root'
PASS = 'mDokHTk9WBWk'
PYTHON = '/root/autodl-tmp/conda_envs/test/bin/python'
PROJECT = '/root/autodl-tmp/graphrag2/ctwd_kge'
LOG_DIR = '/root/autodl-tmp/graphrag2/ctwd_kge/logs'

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

# Kill old processes
print("Killing old processes...")
ssh_cmd("pkill -9 -f 'python.*train' 2>/dev/null; pkill -9 -f 'python.*eval' 2>/dev/null; echo clean", timeout=10)

script = '''#!/root/autodl-tmp/conda_envs/test/bin/python
"""Train C-TWD-KGE (TransE base) for 15 epochs - fair comparison with CompEx."""
import os, sys, torch, json, time, logging
from collections import defaultdict

sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')
from models import C_TWD_KGE
from data.loaders import create_dataloaders
from evaluation.evaluate import evaluate_filtered
from torch.optim import Adam

ts = time.strftime('%Y%m%d_%H%M%S')
log_file = f'/root/autodl-tmp/graphrag2/ctwd_kge/logs/ctwd_kge_15ep_{ts}.log'
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                    handlers=[logging.FileHandler(log_file), logging.StreamHandler()])
logger = logging.getLogger('ctwd_kge')

device = torch.device('cuda')
logger.info("="*60)
logger.info("C-TWD-KGE (TransE base) - 15 epochs")
logger.info("="*60)

train_loader, val_loader, test_loader = create_dataloaders(
    '/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
test_dataset = test_loader.dataset
logger.info(f"Entities: {test_dataset.num_entities}, Relations: {test_dataset.num_relations}")

# C-TWD-KGE with proper TransE base + community loss
model = C_TWD_KGE(
    num_entities=test_dataset.num_entities,
    num_relations=test_dataset.num_relations,
    embedding_dim=256,
    margin=1.0,
    lambda_community=0.1,  # Community loss weight
    gamma_intra=0.01,       # Intra-community weight
    alpha_logit_init=0.0,
    beta_logit_init=0.0
).to(device)

optimizer = Adam(model.parameters(), lr=0.001)
num_epochs = 15

t0 = time.time()
for epoch in range(num_epochs):
    model.train()
    epoch_loss = 0
    batches = 0
    for batch in train_loader:
        pos = batch["pos_triples"].to(device)
        neg = batch["neg_triples"].to(device)
        optimizer.zero_grad()
        loss = model(pos, neg)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        batches += 1
    logger.info(f"Epoch {epoch}: loss={epoch_loss/batches:.4f}")

train_time = time.time() - t0
logger.info(f"Training done in {train_time:.0f}s")

# Save checkpoint
ckpt_path = f'/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_kge_15ep_{ts}.pt'
torch.save({
    'model_state_dict': model.state_dict(),
    'alpha': model.alpha.item() if hasattr(model, 'alpha') else 0,
    'beta': model.beta.item() if hasattr(model, 'beta') else 0,
    'val_loss': epoch_loss/batches
}, ckpt_path)

# Evaluate on FULL test set
logger.info("Evaluating on FULL 3134 test triples...")
mrr, h1, h3, h10 = evaluate_filtered(model, test_dataset.test_triples,
                                      test_dataset.all_triples_set, test_dataset.num_entities)
logger.info(f"Results - MRR: {mrr:.4f}, Hits@1: {h1:.4f}, Hits@3: {h3:.4f}, Hits@10: {h10:.4f}")

results = {
    "MRR": float(mrr),
    "Hits@1": float(h1),
    "Hits@3": float(h3),
    "Hits@10": float(h10),
    "num_test_triples": 3134,
    "training_time_minutes": train_time / 60,
    "epochs": num_epochs,
    "model": "C-TWD-KGE (TransE base)",
    "lambda_community": 0.1,
    "checkpoint_path": ckpt_path
}

results_file = f'/root/autodl-tmp/graphrag2/ctwd_kge/logs/ctwd_kge_15ep_{ts}_results.json'
with open(results_file, 'w') as f:
    json.dump(results, f, indent=2)

print("RESULTS_JSON:" + json.dumps(results))
'''

import base64
encoded = base64.b64encode(script.encode()).decode()
ssh_cmd(f"echo {encoded} | base64 -d > {PROJECT}/scripts/ctwd_kge_15ep.py", timeout=30)

print("\n[Running C-TWD-KGE 15 epochs (~15 min)]...")
out, err = ssh_cmd(f"cd {PROJECT} && {PYTHON} scripts/ctwd_kge_15ep.py 2>&1", timeout=1200)
print(out)

# Show results
cmd = f"ls -lt {LOG_DIR}/ctwd_kge_15ep*results.json 2>/dev/null | head -1"
out, err = ssh_cmd(cmd, timeout=10)
if out.strip():
    fname = out.strip().split()[-1]
    res_cmd = f"cat {fname}"
    out, err = ssh_cmd(res_cmd, timeout=10)
    print(f"\n{'='*60}")
    print("C-TWD-KGE (TransE base) 15 epochs RESULTS:")
    print(out)
    print(f"{'='*60}")