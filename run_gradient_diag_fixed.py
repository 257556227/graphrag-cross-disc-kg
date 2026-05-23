#!/usr/bin/env python3
"""Gradient Diagnostic for TWD parameters - Experiment 0a (RETEST with fixed model)
Trains C-TWD-CompEx for 1 epoch and computes gradient magnitudes for alpha/beta.
"""
import paramiko, time, os, sys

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
print("Experiment 0a: TWD Gradient Diagnostic (RETEST)")
print("="*60)

# Kill old processes
print("\n[Killing old processes...]")
ssh_cmd("killall -9 python 2>/dev/null; sleep 1; echo done", timeout=10)

# Run gradient diagnostic
print("\n[Running gradient diagnostic (fixed model))...]")
os.makedirs(LOG_DIR, exist_ok=True)

# Script uses the FIXED model (now deployed at ctwd_compex.py)
script = '''#!/root/autodl-tmp/conda_envs/test/bin/python
import os, sys, torch, json
from collections import defaultdict

sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')
from models.ctwd_compex import C_TWD_CompEx  # Uses FIXED model (with twd_weight and param_reg)
from data.loaders import create_dataloaders

device = torch.device('cuda')
train_loader, val_loader, test_loader = create_dataloaders(
    '/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
train_dataset = train_loader.dataset

entity_rels = defaultdict(set)
for h, r, t in train_loader.dataset.triples:
    entity_rels[h].add(('out', r))
    entity_rels[t].add(('in', r))

entity_keys = {e: tuple(sorted(entity_rels.get(e, set()))) for e in range(train_dataset.num_entities)}
community_members = defaultdict(list)
for e, key in entity_keys.items():
    community_members[hash(key) % 500].append(e)
community_members = {k: v for k, v in community_members.items() if len(v) >= 5}

model = C_TWD_CompEx(
    num_entities=train_dataset.num_entities,
    num_relations=train_dataset.num_relations,
    embedding_dim=256,
    margin=1.0,
    lambda_community=0.1,
    gamma_intra=0.01,
    alpha_logit_init=0.0,
    beta_logit_init=-2.0
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

print(f"Initial alpha: {torch.sigmoid(model.alpha).item():.4f} (logit={model.alpha.item():.4f})")
print(f"Initial beta: {torch.sigmoid(model.beta).item():.4f} (logit={model.beta.item():.4f})")
print(f"Initial twd_weight: {model.twd_weight.item():.4f}")

model.train()
for batch in train_loader:
    pos_triples = batch["pos_triples"].to(device)
    neg_triples = batch["neg_triples"].to(device)
    optimizer.zero_grad()
    loss = model(pos_triples, neg_triples, community_members)
    print("Total loss:", loss.item())
    loss.backward()
    for name, param in model.named_parameters():
        if param.grad is not None:
            gnorm = param.grad.norm().item()
            if gnorm > 0:
                print("Gradient for", name, ":", gnorm)
    print("Alpha: value=", model.alpha.item(), "grad=", model.alpha.grad)
    print("Beta: value=", model.beta.item(), "grad=", model.beta.grad)
    optimizer.step()
    break

alpha_gnorm = model.alpha.grad.norm().item() if model.alpha.grad is not None else 0.0
beta_gnorm = model.beta.grad.norm().item() if model.beta.grad is not None else 0.0

results = {
    "alpha_grad_norm": alpha_gnorm,
    "beta_grad_norm": beta_gnorm,
    "loss": loss.item(),
    "STOPPED": alpha_gnorm < 1e-8 and beta_gnorm < 1e-8,
    "reason": "gradients_too_small" if alpha_gnorm < 1e-8 and beta_gnorm < 1e-8 else None
}
print("Results:", results)
print("FIX WORKS:", alpha_gnorm > 1e-8 or beta_gnorm > 1e-8)
with open("/root/autodl-tmp/graphrag2/ctwd_kge/logs/gradient_diag_results.json", "w") as f:
    json.dump(results, f, indent=2)
'''

import base64
encoded = base64.b64encode(script.encode()).decode()
cmd = f'echo {encoded} | base64 -d > /root/autodl-tmp/graphrag2/ctwd_kge/scripts/gradient_diag_fixed.py'
ssh_cmd(cmd, timeout=30)

cmd = f'cd {PROJECT} && {PYTHON} scripts/gradient_diag_fixed.py 2>&1'
out, err = ssh_cmd(cmd, timeout=120)
print(out)

# Read results
cmd = f'cat {LOG_DIR}/gradient_diag_results.json 2>/dev/null || echo "{{}}"'
out, err = ssh_cmd(cmd, timeout=10)
print(f"\n{'='*60}")
print("GRADIENT DIAGNOSTIC RESULTS:")
print(out)
print(f"{'='*60}")

import json
try:
    results = json.loads(out)
    if results.get("STOPPED"):
        print("\n*** STOP TRIGGERED: gradients too small ***")
    else:
        print(f"\n*** Gradients non-zero (alpha={results.get('alpha_grad_norm')}, beta={results.get('beta_grad_norm')}) - CAN PROCEED to Experiment 0b ***")
except:
    print("\n*** Could not parse results ***")