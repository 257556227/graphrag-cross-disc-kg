#!/usr/bin/env python3
"""Train C-TWD-RotatE for 15 epochs and evaluate (no checkpoint save)."""
import paramiko
import time
import json
import base64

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

# Ensure model file exists
ctwd_rotate_model = '''import torch
import torch.nn as nn
import numpy as np
from .rotate import RotatE


class C_TWD_RotatE(RotatE):
    """
    Community-aware and Three-way Decision enhanced RotatE.
    Extends RotatE with:
    1. Community regularization (intra-community cohesion)
    2. Three-way decision self-enhancement (differentiable loss term)
    """

    def __init__(self, num_entities, num_relations, embedding_dim, margin=1.0,
                 lambda_community=0.1, gamma_intra=0.01,
                 alpha_logit_init=0.0, beta_logit_init=-2.0):
        super().__init__(num_entities, num_relations, embedding_dim, margin)

        # Learnable TWD thresholds (sigmoid-gated)
        self.alpha_logit = nn.Parameter(torch.tensor(alpha_logit_init))
        self.beta_logit = nn.Parameter(torch.tensor(beta_logit_init))

        # Community regularization params
        self.lambda_community = lambda_community
        self.gamma_intra = gamma_intra

    @property
    def alpha(self):
        """Alpha in (0.5, 1.0)"""
        return torch.sigmoid(self.alpha_logit) * 0.5 + 0.5

    @property
    def beta(self):
        """Beta in (0.1, 0.5)"""
        return torch.sigmoid(self.beta_logit) * 0.4 + 0.1

    def twd_loss(self, pos_score, neg_score):
        """Three-way decision loss - boundary entities get extra penalty."""
        confidence = torch.sigmoid(pos_score.detach())
        alpha = self.alpha
        beta = self.beta
        boundary_mask = ((confidence > beta) & (confidence < alpha)).float()
        return (boundary_mask * torch.abs(alpha - beta)).mean()

    def community_intra_loss(self, community_members):
        """Intra-community cohesion: pull same-community entities closer."""
        if not community_members:
            return torch.tensor(0.0, device=self.entity_embedding.weight.device)

        embeddings = self.entity_embedding.weight
        total_loss = 0.0
        count = 0

        for cid, members in community_members.items():
            if len(members) < 2:
                continue
            emb_c = embeddings[members]
            pairwise_dists = torch.cdist(emb_c, emb_c, p=2)
            loss_c = pairwise_dists.sum() / (len(members) ** 2)
            total_loss += loss_c
            count += 1

        if count == 0:
            return torch.tensor(0.0, device=embeddings.device)
        return total_loss / count

    def forward(self, pos_triples, neg_triples, community_members=None):
        h = pos_triples[:, 0]
        r = pos_triples[:, 1]
        t = pos_triples[:, 2]
        pos_score = self.score(h, r, t)

        h_neg = neg_triples[:, 0]
        r_neg = neg_triples[:, 1]
        t_neg = neg_triples[:, 2]
        neg_score = self.score(h_neg, r_neg, t_neg)

        base_loss = torch.clamp(self.margin + neg_score - pos_score, min=0).mean()
        twd = self.twd_loss(pos_score, neg_score)
        comm = self.community_intra_loss(community_members) if community_members else torch.tensor(0.0, device=pos_score.device)
        total_loss = base_loss + self.lambda_community * comm + 0.01 * twd

        return total_loss
'''

encoded = base64.b64encode(ctwd_rotate_model.encode()).decode()
ssh_cmd(f"echo '{encoded}' | base64 -d > {PROJECT}/models/ctwd_rotate.py", timeout=15)

# Verify
out, err = ssh_cmd(f"head -3 {PROJECT}/models/ctwd_rotate.py", timeout=10)
print("Model file verified:", out.strip())

# Create combined training+evaluation script
train_script = '''#!/root/autodl-tmp/conda_envs/test/bin/python
"""Train C-TWD-RotatE for 15 epochs and evaluate."""
import os, sys, torch, json, time, logging

sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')
from models import C_TWD_RotatE
from data.loaders import create_dataloaders
from evaluation.evaluate import evaluate_filtered
from torch.optim import Adam

ts = time.strftime('%Y%m%d_%H%M%S')
log_file = f'/root/autodl-tmp/graphrag2/ctwd_kge/logs/ctwd_rotate_15ep_{ts}.log'
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                    handlers=[logging.FileHandler(log_file), logging.StreamHandler()])
logger = logging.getLogger('ctwd_rotate')

device = torch.device('cuda')
logger.info("="*60)
logger.info("C-TWD-RotatE - 15 epochs")
logger.info("="*60)

train_loader, val_loader, test_loader = create_dataloaders(
    '/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
test_dataset = test_loader.dataset
logger.info(f"Entities: {test_dataset.num_entities}, Relations: {test_dataset.num_relations}")

model = C_TWD_RotatE(
    num_entities=test_dataset.num_entities,
    num_relations=test_dataset.num_relations,
    embedding_dim=256,
    margin=1.0,
    lambda_community=0.1,
    gamma_intra=0.01,
    alpha_logit_init=0.0,
    beta_logit_init=-2.0
).to(device)

logger.info(f"Model: C-TWD-RotatE (embedding_dim=256, margin=1.0, lambda_community=0.1)")
logger.info(f"  alpha_logit_init=0.0 -> alpha={model.alpha.item():.4f}")
logger.info(f"  beta_logit_init=-2.0 -> beta={model.beta.item():.4f}")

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
logger.info(f"Training done in {train_time:.0f}s ({train_time/60:.1f} min)")

# Evaluate on FULL test set - keep model on GPU, no checkpoint save
logger.info("Evaluating on FULL 3134 test triples...")
model.eval()
with torch.no_grad():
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
    "model": "C-TWD-RotatE",
    "embedding_dim": 256,
    "margin": 1.0,
    "lambda_community": 0.1,
    "alpha_logit_init": 0.0,
    "beta_logit_init": -2.0
}

results_file = f'/root/autodl-tmp/graphrag2/ctwd_kge/logs/ctwd_rotate_15ep_{ts}_results.json'
with open(results_file, 'w') as f:
    json.dump(results, f, indent=2)

print("RESULTS_JSON:" + json.dumps(results))
'''

encoded_train = base64.b64encode(train_script.encode()).decode()
ssh_cmd(f"echo '{encoded_train}' | base64 -d > {PROJECT}/scripts/ctwd_rotate_15ep.py", timeout=15)

print("\n[Running C-TWD-RotatE 15 epochs with evaluation]")
out, err = ssh_cmd(f"cd {PROJECT} && {PYTHON} scripts/ctwd_rotate_15ep.py 2>&1", timeout=1800)
print(out)
if err:
    print("STDERR:", err[:500])

# Fetch results
out, err = ssh_cmd(f"ls -lt {LOG_DIR}/ctwd_rotate_15ep*results.json 2>/dev/null | head -1", timeout=10)
if out.strip():
    parts = out.strip().split()
    if len(parts) > 0:
        fname = parts[-1]
        out2, err2 = ssh_cmd(f"cat {fname}", timeout=10)
        print("\n" + "="*60)
        print("C-TWD-RotatE Results (15 epochs, unified config):")
        print(out2)
        print("="*60)