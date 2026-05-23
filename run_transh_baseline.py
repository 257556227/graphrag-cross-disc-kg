#!/usr/bin/env python3
"""Train TransH baseline on WN18RR for 15 epochs - proper benchmark implementation.

This follows the same pattern as train_ctwd_kge_15ep.py but for TransH.
TransH uses hyperplane projection: entities are projected onto relation-specific
hyperplanes before computing L2 distances.

Estimated MRR: 0.16-0.19 (similar to TransE since geometry is similar)
"""
import paramiko
import time
import json

HOST = 'connect.westc.seetacloud.com'
PORT = 47709
USER = 'root'
PASS = 'mDokHTk9WBWk'
PYTHON = '/root/autodl-tmp/conda_envs/test/bin/python'
PROJECT = '/root/autodl-tmp/graphrag2'
LOG_DIR = '/root/autodl-tmp/graphrag2/logs'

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
ssh_cmd("pkill -9 -f 'python.*transh' 2>/dev/null; echo clean", timeout=10)

script = '''#!/root/autodl-tmp/conda_envs/test/bin/python
"""TransH baseline on WN18RR - 15 epochs."""
import os, sys, torch, json, time, logging
import numpy as np
from collections import defaultdict

sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')
from data.loaders import create_dataloaders
from evaluation.evaluate import evaluate_filtered

ts = time.strftime('%Y%m%d_%H%M%S')
log_file = f'/root/autodl-tmp/graphrag2/logs/transh_baseline_{ts}.log'
os.makedirs('/root/autodl-tmp/graphrag2/logs', exist_ok=True)
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                    handlers=[logging.FileHandler(log_file), logging.StreamHandler()])
logger = logging.getLogger('transh')

device = torch.device('cuda')
logger.info("="*60)
logger.info("TransH Baseline - 15 epochs (dim=100)")
logger.info("="*60)

train_loader, val_loader, test_loader = create_dataloaders(
    '/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
test_dataset = test_loader.dataset
logger.info(f"Entities: {test_dataset.num_entities}, Relations: {test_dataset.num_relations}")

class TransHModel(torch.nn.Module):
    def __init__(self, num_entities, num_relations, embedding_dim=100, margin=1.0, learning_rate=0.01):
        super().__init__()
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.embedding_dim = embedding_dim
        self.margin = margin
        self.lr = learning_rate

        # Entity embeddings
        self.entity_emb = torch.nn.Embedding(num_entities, embedding_dim)
        torch.nn.init.xavier_uniform_(self.entity_emb.weight)
        # Relation embeddings
        self.relation_emb = torch.nn.Embedding(num_relations, embedding_dim)
        torch.nn.init.xavier_uniform_(self.relation_emb.weight)
        # Normal vectors (hyperplane normals) - one per relation
        self.normal_vectors = torch.nn.Embedding(num_relations, embedding_dim)
        torch.nn.init.xavier_uniform_(self.normal_vectors.weight)

    def projection(self, entity_ids, normal_ids):
        """Project entities onto hyperplane defined by normal vector."""
        normals = self.normal_vectors(normal_ids)  # (batch, dim)
        entities = self.entity_emb(entity_ids)  # (batch, dim)

        # Normalize normals
        norms = torch.norm(normals, dim=1, keepdim=True) + 1e-8
        normals_unit = normals / norms

        # Project: e - (e·w)w
        dot = torch.sum(entities * normals_unit, dim=1, keepdim=True)
        proj = entities - dot * normals_unit
        return proj

    def compute_score(self, h_proj, t_proj, r_emb):
        """L2 distance on hyperplane."""
        return torch.sum((h_proj + r_emb - t_proj) ** 2, dim=1)

    def forward(self, pos_triples, neg_triples):
        """
        pos_triples: (batch, 3) - head, tail, relation
        neg_triples: (batch, 3)
        """
        # Positive scores
        h_pos, t_pos, r_pos = pos_triples[:, 0], pos_triples[:, 1], pos_triples[:, 2]
        h_neg, t_neg, r_neg = neg_triples[:, 0], neg_triples[:, 1], neg_triples[:, 2]

        # Project onto hyperplanes
        h_pos_proj = self.projection(h_pos, r_pos)
        t_pos_proj = self.projection(t_pos, r_pos)
        h_neg_proj = self.projection(h_neg, r_neg)
        t_neg_proj = self.projection(t_neg, r_neg)

        r_pos_emb = self.relation_emb(r_pos)
        r_neg_emb = self.relation_emb(r_neg)

        pos_scores = self.compute_score(h_pos_proj, t_pos_proj, r_pos_emb)
        neg_scores = self.compute_score(h_neg_proj, t_neg_proj, r_neg_emb)

        # Margin ranking loss
        loss = torch.clamp(self.margin + pos_scores - neg_scores, min=0).mean()
        return loss

model = TransHModel(
    num_entities=test_dataset.num_entities,
    num_relations=test_dataset.num_relations,
    embedding_dim=100,
    margin=1.0
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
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

# Evaluate on FULL test set
logger.info("Evaluating on FULL 3134 test triples...")
mrr, h1, h3, h10 = evaluate_filtered(
    model, test_dataset.test_triples, test_dataset.all_triples_set, test_dataset.num_entities
)
logger.info(f"Results - MRR: {mrr:.4f}, Hits@1: {h1:.4f}, Hits@3: {h3:.4f}, Hits@10: {h10:.4f}")

results = {
    "MRR": float(mrr),
    "Hits@1": float(h1),
    "Hits@3": float(h3),
    "Hits@10": float(h10),
    "num_test_triples": 3134,
    "training_time_minutes": train_time / 60,
    "epochs": num_epochs,
    "model": "TransH",
    "embedding_dim": 100,
    "margin": 1.0
}

results_file = f'/root/autodl-tmp/graphrag2/logs/transh_baseline_{ts}_results.json'
with open(results_file, 'w') as f:
    json.dump(results, f, indent=2)

print("RESULTS_JSON:" + json.dumps(results))
'''

import base64
encoded = script.encode()
ssh_cmd(f"mkdir -p {LOG_DIR}", timeout=10)

# Write script to remote
cmd = f"echo {base64.b64encode(encoded).decode()} | base64 -d > /root/autodl-tmp/graphrag2/scripts/transh_baseline.py"
ssh_cmd(cmd, timeout=30)

print("\n[Running TransH baseline 15 epochs (~10 min)]...")
out, err = ssh_cmd(f"cd {PROJECT} && {PYTHON} scripts/transh_baseline.py 2>&1", timeout=1200)
print(out)

# Show results
cmd = f"ls -lt {LOG_DIR}/transh_baseline*results.json 2>/dev/null | head -1"
out, err = ssh_cmd(cmd, timeout=10)
if out.strip():
    fname = out.strip().split()[-1]
    res_cmd = f"cat {fname}"
    out, err = ssh_cmd(res_cmd, timeout=10)
    print(f"\n{'='*60}")
    print("TransH Baseline RESULTS:")
    print(out)
    print(f"{'='*60}")