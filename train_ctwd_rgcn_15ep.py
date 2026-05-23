#!/usr/bin/env python3
"""Train C-TWD-RGCN for 15 epochs - R-GCN base with community loss + TWD.

This script creates a C-TWD-RGCN model by wrapping R-GCN with community loss
and TWD (Three-way Decision) loss, trained for 15 epochs on WN18RR.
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
"""Train C-TWD-RGCN for 15 epochs - R-GCN base with community loss + TWD."""
import os, sys, torch, json, time, logging
from collections import defaultdict

sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')
from models import RGCN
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
logger.info("C-TWD-RGCN - 15 epochs")
logger.info("="*60)

train_loader, val_loader, test_loader = create_dataloaders(
    '/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
test_dataset = test_loader.dataset
logger.info(f"Entities: {test_dataset.num_entities}, Relations: {test_dataset.num_relations}")

# Build entity relation signatures for community detection
entity_rels = defaultdict(set)
for h, r, t in train_loader.dataset.triples:
    entity_rels[h].add(('out', r))
    entity_rels[t].add(('in', r))

entity_keys = {e: tuple(sorted(entity_rels.get(e, set()))) for e in range(test_dataset.num_entities)}
community_members = defaultdict(list)
for e, key in entity_keys.items():
    community_members[hash(key) % 500].append(e)
community_members = {k: v for k, v in community_members.items() if len(v) >= 5}
logger.info(f"Communities: {len(community_members)}, avg size: {sum(len(v) for v in community_members.values())/max(1,len(community_members)):.1f}")

# C-TWD-RGCN: R-GCN base with community loss + TWD
# We create a wrapper that adds community loss and TWD to R-GCN
class C_TWD_RGCN(torch.nn.Module):
    def __init__(self, base_model, lambda_community=0.1, gamma_intra=0.01,
                 alpha_logit_init=0.0, beta_logit_init=-2.0):
        super().__init__()
        self.base_model = base_model
        self.lambda_community = lambda_community
        self.gamma_intra = gamma_intra
        # TWD boundary parameters
        self.alpha = torch.nn.Parameter(torch.tensor(alpha_logit_init))
        self.beta = torch.nn.Parameter(torch.tensor(beta_logit_init))

    def community_loss(self):
        """Community cohesion loss - entities in same community should be close."""
        loss = 0.0
        emb = self.base_model.entity_embeddings.weight
        for comm_id, members in community_members.items():
            if len(members) < 2:
                continue
            comm_emb = emb[list(members)]
            # Intra-community: mean embedding should be close to all members
            mean_emb = comm_emb.mean(dim=0)
            loss += (comm_emb - mean_emb).pow(2).mean()
        return loss

    def twd_loss(self, pos_score, neg_score):
        """Three-way Decision loss for boundary region."""
        alpha_sigmoid = torch.sigmoid(self.alpha)
        beta_sigmoid = torch.sigmoid(self.beta)
        pos_conf = torch.sigmoid(pos_score)
        neg_conf = torch.sigmoid(neg_score)
        # Boundary region: beta < confidence <= alpha
        pos_boundary = ((pos_conf > beta_sigmoid) & (pos_conf <= alpha_sigmoid)).float()
        neg_boundary = ((neg_conf > beta_sigmoid) & (neg_conf <= alpha_sigmoid)).float()
        twd = (pos_boundary * (1 - pos_conf) + neg_boundary * neg_conf).mean()
        return twd * self.lambda_community

    def forward(self, pos_triples, neg_triples):
        pos_score = self.base_model.score(pos_triples)
        neg_score = self.base_model.score(neg_triples)
        # Base loss (margin-based)
        base_loss = torch.clamp(pos_score - neg_score + 1.0, min=0.0).mean()
        # Community loss
        comm_loss = self.community_loss() * self.gamma_intra
        # TWD loss
        twd = self.twd_loss(pos_score, neg_score)
        return base_loss + comm_loss + twd

# Create R-GCN base model
base_model = RGCN(
    num_entities=test_dataset.num_entities,
    num_relations=test_dataset.num_relations,
    embedding_dim=256
).to(device)

# Wrap with C-TWD
model = C_TWD_RGCN(
    base_model,
    lambda_community=0.1,
    gamma_intra=0.01,
    alpha_logit_init=0.0,
    beta_logit_init=-2.0
).to(device)

logger.info(f"Params: {sum(p.numel() for p in model.parameters())}")
logger.info(f"Initial alpha: {torch.sigmoid(model.alpha).item():.4f}")
logger.info(f"Initial beta: {torch.sigmoid(model.beta).item():.4f}")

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
ckpt_path = f'/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_rgcn_15ep_{ts}.pt'
torch.save({
    'model_state_dict': model.state_dict(),
    'alpha': model.alpha.item(),
    'beta': model.beta.item(),
    'val_loss': epoch_loss/batches
}, ckpt_path)

# Evaluate on FULL test set
logger.info("Evaluating on FULL 3134 test triples...")
mrr, h1, h3, h10 = evaluate_filtered(model.base_model, test_dataset.test_triples,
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
    "model": "C-TWD-RGCN",
    "lambda_community": 0.1,
    "gamma_intra": 0.01,
    "checkpoint_path": ckpt_path
}

results_file = f'/root/autodl-tmp/graphrag2/ctwd_kge/logs/ctwd_rgcn_15ep_{ts}_results.json'
with open(results_file, 'w') as f:
    json.dump(results, f, indent=2)

print("RESULTS_JSON:" + json.dumps(results))
'''

import base64
encoded = base64.b64encode(script.encode()).decode()
ssh_cmd(f"echo {encoded} | base64 -d > {PROJECT}/scripts/ctwd_rgcn_15ep.py", timeout=30)

print("\n[Running C-TWD-RGCN 15 epochs (~45 min)]...")
out, err = ssh_cmd(f"cd {PROJECT} && {PYTHON} scripts/ctwd_rgcn_15ep.py 2>&1", timeout=1800)
print(out[-8000:] if len(out) > 8000 else out)

# Show results
cmd = f"ls -lt {LOG_DIR}/ctwd_rgcn_15ep*results.json 2>/dev/null | head -1"
out, err = ssh_cmd(cmd, timeout=10)
if out.strip():
    fname = out.strip().split()[-1]
    res_cmd = f"cat {fname}"
    out, err = ssh_cmd(res_cmd, timeout=10)
    print(f"\n{'='*60}")
    print("C-TWD-RGCN 15 epochs RESULTS:")
    print(out)
    print(f"{'='*60}")
