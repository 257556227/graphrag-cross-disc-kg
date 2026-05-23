#!/usr/bin/env python3
"""Execute C-TWD-RGCN experiment on remote GPU server."""
import os
import sys
import time
import json
import base64
import paramiko

HOST = 'connect.westc.seetacloud.com'
PORT = 47709
USER = 'root'
PASS = 'mDokHTk9WBWk'
PYTHON = '/root/autodl-tmp/conda_envs/test/bin/python'
PROJECT = '/root/autodl-tmp/graphrag2/ctwd_kge'
LOG_DIR = f'{PROJECT}/logs'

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

# C-TWD-RGCN training script with R-GCN base + community loss + TWD loss
script = '''#!/root/autodl-tmp/conda_envs/test/bin/python
"""Train C-TWD-RGCN (R-GCN base + Community Loss + TWD Loss) for 15 epochs."""
import os, sys, torch, json, time, logging, numpy as np
from collections import defaultdict

sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')
from models import R_GCN
from data.loaders import create_dataloaders
from evaluation.evaluate import evaluate_filtered
from torch.optim import Adam

ts = time.strftime('%Y%m%d_%H%M%S')
log_file = f'/root/autodl-tmp/graphrag2/ctwd_kge/logs/ctwd_rgcn_15ep_{ts}.log'
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                    handlers=[logging.FileHandler(log_file), logging.StreamHandler()])
logger = logging.getLogger('ctwd_rgcn')

device = torch.device('cuda')
logger.info("="*60)
logger.info("C-TWD-RGCN (R-GCN base) - 15 epochs")
logger.info("="*60)

# Create dataloaders
train_loader, val_loader, test_loader = create_dataloaders(
    '/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
test_dataset = test_loader.dataset
logger.info(f"Entities: {test_dataset.num_entities}, Relations: {test_dataset.num_relations}")
logger.info(f"Test triples: {len(test_dataset.test_triples)}")

# Build graph for R-GCN
train_triples = test_dataset.train_triples
all_triples = test_dataset.all_triples_set

# Create adjacency list for R-GCN
from collections import defaultdict
adj_list = defaultdict(list)
rel_list = defaultdict(list)
for (h, r, t) in train_triples:
    adj_list[h].append(t)
    rel_list[h].append(r)
    adj_list[t].append(h)
    rel_list[t].append(r + test_dataset.num_relations)

# Create edge_index and edge_type tensors
edge_idx_list = []
edge_type_list = []
for src, dsts in adj_list.items():
    for i, dst in enumerate(dsts):
        edge_idx_list.append([src, dst])
        edge_type_list.append(rel_list[src][i])
edge_idx = torch.tensor(edge_idx_list, dtype=torch.long).t().contiguous().to(device)
edge_type = torch.tensor(edge_type_list, dtype=torch.long).to(device)
num_relations = test_dataset.num_relations * 2  # bidirectional

logger.info(f"Graph: {edge_idx.shape[1]} edges, {num_relations} relation types")

# C-TWD-RGCN: R-GCN with community loss and TWD loss
model = R_GCN(
    num_entities=test_dataset.num_entities,
    num_relations=test_dataset.num_relations,
    embedding_dim=256,
    loss_type='twd',  # TWD loss
    margin=1.0,
    lambda_community=0.1,
    gamma_intra=0.01,
    alpha_logit_init=0.0,
    beta_logit_init=-2.0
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
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        epoch_loss += loss.item()
        batches += 1
    logger.info(f"Epoch {epoch}: loss={epoch_loss/batches:.4f}")

train_time = time.time() - t0
logger.info(f"Training done in {train_time:.0f}s")

# Save checkpoint
ckpt_path = f'/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_rgcn_15ep_{ts}.pt'
torch.save({
    'model_state_dict': model.state_dict(),
    'alpha': model.alpha.item() if hasattr(model, 'alpha') else 0,
    'beta': model.beta.item() if hasattr(model, 'beta') else 0,
    'train_loss': epoch_loss/batches
}, ckpt_path)
logger.info(f"Checkpoint saved: {ckpt_path}")

# Evaluate on FULL test set (3134 triples)
logger.info("Evaluating on FULL 3134 test triples...")
mrr, h1, h3, h10 = evaluate_filtered(
    model,
    test_dataset.test_triples,
    all_triples,
    test_dataset.num_entities
)
logger.info(f"Results - MRR: {mrr:.4f}, Hits@1: {h1:.4f}, Hits@3: {h3:.4f}, Hits@10: {h10:.4f}")

results = {
    "MRR": float(mrr),
    "Hits@1": float(h1),
    "Hits@3": float(h3),
    "Hits@10": float(h10),
    "num_test_triples": len(test_dataset.test_triples),
    "training_time_minutes": train_time / 60,
    "epochs": num_epochs,
    "model": "C-TWD-RGCN (R-GCN base)",
    "lambda_community": 0.1,
    "gamma_intra": 0.01,
    "alpha_logit_init": 0.0,
    "beta_logit_init": -2.0,
    "checkpoint_path": ckpt_path
}

results_file = f'/root/autodl-tmp/graphrag2/ctwd_kge/logs/ctwd_rgcn_15ep_{ts}_results.json'
with open(results_file, 'w') as f:
    json.dump(results, f, indent=2)

print("RESULTS_JSON:" + json.dumps(results))
'''

import base64
encoded = base64.b64encode(script.encode()).decode()

print("Uploading C-TWD-RGCN training script...")
ssh_cmd(f"mkdir -p {PROJECT}/scripts", timeout=10)
ssh_cmd(f"echo {encoded} | base64 -d > {PROJECT}/scripts/ctwd_rgcn_15ep.py", timeout=30)

# Verify script uploaded
out, _ = ssh_cmd(f"wc -l {PROJECT}/scripts/ctwd_rgcn_15ep.py", timeout=10)
print(f"Script lines: {out.strip()}")

print("\n=== Running C-TWD-RGCN Training (15 epochs, ~15 min) ===")
start = time.time()
out, err = ssh_cmd(f"cd {PROJECT} && {PYTHON} scripts/ctwd_rgcn_15ep.py 2>&1", timeout=1200)
print(out)
if err:
    print(f"STDERR: {err}")

elapsed = time.time() - start

# Fetch results
print("\n=== Fetching Results ===")
out, _ = ssh_cmd(f"ls -lt {LOG_DIR}/ctwd_rgcn_15ep*results.json 2>/dev/null | head -1", timeout=10)
if out.strip():
    fname = out.strip().split()[-1]
    res_out, _ = ssh_cmd(f"cat {fname}", timeout=10)
    print(f"\n{'='*60}")
    print("C-TWD-RGCN Results (15 epochs, unified config):")
    print(res_out)
    print(f"{'='*60}")
    # Format output
    try:
        results = json.loads(res_out)
        print(f"""
C-TWD-RGCN Results (15 epochs, unified config):
- MRR: {results['MRR']:.4f}
- Hits@1: {results['Hits@1']:.4f}
- Hits@3: {results['Hits@3']:.4f}
- Hits@10: {results['Hits@10']:.4f}
- Training time: {results['training_time_minutes']:.1f} minutes""")
    except:
        print(res_out)
else:
    print("No results file found - check training output above")

print(f"\nTotal execution time: {elapsed/60:.1f} minutes")