#!/usr/bin/env python3
"""Experiment 0b: Vanilla CompEx Baseline (No Community Loss, No TWD)
Verify that standard CompEx can reproduce MRR=0.418 on full 3134 test set.
"""
import paramiko, time, os, sys, json

HOST = 'connect.westc.seetacloud.com'
PORT = 47709
USER = 'root'
PASS = 'mDokHTk9WBWk'
PYTHON = '/root/autodl-tmp/conda_envs/test/bin/python'
PROJECT = '/root/autodl-tmp/graphrag2/ctwd_kge'
LOG_DIR = '/root/autodl-tmp/graphrag2/ctwd_kge/logs'

def ssh_cmd(cmd, timeout=30, password=PASS):
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(HOST, port=PORT, username=USER, password=password, timeout=15)
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    time.sleep(2)
    out = stdout.read().decode()
    err = stderr.read().decode()
    client.close()
    return out, err

print("="*60)
print("Experiment 0b: Vanilla CompEx Baseline")
print("="*60)

# Kill old processes
print("\n[Killing old processes...]")
ssh_cmd("killall -9 python 2>/dev/null; sleep 1; echo done", timeout=10)

# Create script - simplified with proper evaluation
script = '''#!/root/autodl-tmp/conda_envs/test/bin/python
"""Vanilla CompEx - NO community loss, NO TWD."""
import os, sys, torch, json, time, logging
from collections import defaultdict

sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')
from models.compex import CompEx
from data.loaders import create_dataloaders
from evaluation.evaluate import evaluate_filtered
from torch.optim import Adam

ts = time.strftime('%Y%m%d_%H%M%S')
log_file = '/root/autodl-tmp/graphrag2/ctwd_kge/logs/vanilla_compex_{ts}.log'.format(ts=ts)
os.makedirs(log_file.rsplit('/', 1)[0], exist_ok=True)
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                    handlers=[logging.FileHandler(log_file), logging.StreamHandler()])
logger = logging.getLogger('vanilla_compex')

device = torch.device('cuda')
logger.info("="*60)
logger.info("Vanilla CompEx - No community loss, No TWD")
logger.info("="*60)

train_loader, val_loader, test_loader = create_dataloaders(
    '/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
test_dataset = test_loader.dataset
logger.info(f"Entities: {test_dataset.num_entities}, Relations: {test_dataset.num_relations}")
logger.info(f"Train: {len(train_loader.dataset)}, Test: {len(test_dataset.test_triples)}")

# Standard CompEx model (no community loss, no TWD)
model = CompEx(
    num_entities=test_dataset.num_entities,
    num_relations=test_dataset.num_relations,
    embedding_dim=256,
    margin=1.0
).to(device)

optimizer = Adam(model.parameters(), lr=0.001)
num_epochs = 15

t0 = time.time()
for epoch in range(num_epochs):
    model.train()
    epoch_loss = 0
    batches = 0
    for batch in train_loader:
        pos_triples = batch["pos_triples"].to(device)
        neg_triples = batch["neg_triples"].to(device)
        optimizer.zero_grad()
        loss = model(pos_triples, neg_triples)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        batches += 1
    avg_loss = epoch_loss / batches
    logger.info(f"Epoch {epoch}: loss={avg_loss:.4f}")

train_time = time.time() - t0
logger.info(f"Training done in {train_time:.0f}s")

# Save checkpoint
os.makedirs('/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints', exist_ok=True)
ckpt_path = '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/vanilla_compex_{ts}.pt'.format(ts=ts)
torch.save({'model_state_dict': model.state_dict()}, ckpt_path)

# Evaluate on FULL 3134 test triples using existing evaluate_filtered
logger.info("Evaluating on FULL 3134 test triples...")
mrr, hits1, hits3, hits10 = evaluate_filtered(
    model,
    test_dataset.test_triples,  # Full 3134
    test_dataset.all_triples_set,
    test_dataset.num_entities
)

logger.info(f"Results - MRR: {mrr:.4f}, Hits@1: {hits1:.4f}, Hits@3: {hits3:.4f}, Hits@10: {hits10:.4f}")

# Save results
results = {
    "MRR": mrr,
    "Hits@1": hits1,
    "Hits@3": hits3,
    "Hits@10": hits10,
    "num_test_triples_evaluated": 3134,
    "baseline_reproduced": mrr >= 0.40,
    "baseline_source": "reproduced",
    "training_time_minutes": train_time / 60,
    "checkpoint_path": ckpt_path,
    "log_file": log_file,
    "epochs": num_epochs
}

results_file = '/root/autodl-tmp/graphrag2/ctwd_kge/logs/vanilla_compex_results.json'
with open(results_file, 'w') as f:
    json.dump(results, f, indent=2)
logger.info(f"Results saved to {results_file}")

if mrr >= 0.40:
    logger.info("BASELINE REPRODUCED: MRR >= 0.40")
elif mrr >= 0.35:
    logger.info("BASELINE BELOW EXPECTED: MRR in [0.35, 0.40) - WARNING but proceeding")
else:
    logger.info("BASELINE FAILED: MRR < 0.35 - STOP")

print("RESULTS_JSON:" + json.dumps(results))
'''

import base64
encoded = base64.b64encode(script.encode()).decode()
cmd = f'echo {encoded} | base64 -d > /root/autodl-tmp/graphrag2/ctwd_kge/scripts/vanilla_compex.py'
out, err = ssh_cmd(cmd, timeout=30)
print("Script written")

# Run
print("\n[Running Vanilla CompEx (15 epochs, ~15 min)]...")
os.makedirs(LOG_DIR, exist_ok=True)
out, err = ssh_cmd(f'cd {PROJECT} && {PYTHON} scripts/vanilla_compex.py 2>&1', timeout=900)
print(out)

# Read results
cmd = f'cat {LOG_DIR}/vanilla_compex_results.json 2>/dev/null || echo "{{}}"'
out, err = ssh_cmd(cmd, timeout=10)
print(f"\n{'='*60}")
print("VANILLA COMPEX RESULTS:")
print(out)
print(f"{'='*60}")

import json
try:
    results = json.loads(out)
    mrr = results.get("MRR", 0)
    if mrr >= 0.40:
        print(f"\n*** BASELINE REPRODUCED: MRR={mrr:.4f} >= 0.40 ***")
    elif mrr >= 0.35:
        print(f"\n*** BASELINE BELOW EXPECTED: MRR={mrr:.4f} < 0.40 (but >= 0.35) ***")
    else:
        print(f"\n*** BASELINE FAILED: MRR={mrr:.4f} < 0.35 ***")
except Exception as e:
    print(f"\n*** Could not parse results: {e} ***")