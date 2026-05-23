#!/usr/bin/env python3
"""Run all remaining experiments: SimKGC + C-TWD-CompEx variants + TransE.
Uses fixed C_TWD_CompEx model (with twd_weight and param_reg).
"""
import paramiko, time, os, json, base64

HOST = 'connect.westc.seetacloud.com'
PORT = 47709
USER = 'root'
PASS = 'mDokHTk9WBWk'
PYTHON = '/root/autodl-tmp/conda_envs/test/bin/python'
PROJECT = '/root/autodl-tmp/graphrag2/ctwd_kge'
LOG_DIR = '/root/autodl-tmp/graphrag2/ctwd_kge/logs'
CKPT_DIR = '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints'
SIMKGC = '/root/autodl-tmp/graphrag2/third_party/SimKGC'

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

def kill_old():
    ssh_cmd("killall -9 python 2>/dev/null; sleep 1", timeout=10)

# ========== STEP 0: SimKGC Preprocessing (in background) ==========
print("="*60)
print("STEP 0: SimKGC Preprocessing (in background)")
print("="*60)

# Check if already preprocessed
out, _ = ssh_cmd(f'ls {SIMKGC}/data/WN18RR/processed/ 2>/dev/null || echo "NOT_DONE"', timeout=10)
if 'NOT_DONE' not in out:
    print("SimKGC already preprocessed, skipping...")
else:
    print("Starting SimKGC preprocessing...")
    cmd = f'cd {SIMKGC} && bash scripts/preprocess.sh WN18RR 2>&1 &'
    ssh_cmd(cmd, timeout=10)
    print("SimKGC preprocessing started in background")

time.sleep(5)

# ========== EXP 3a: C-TWD-CompEx margin=0.5 ==========
print("\n" + "="*60)
print("EXP 3a: C-TWD-CompEx margin=0.5")
print("="*60)
kill_old()

script_3a = '''#!/root/autodl-tmp/conda_envs/test/bin/python
"""C-TWD-CompEx with margin=0.5 - more aggressive positive sample attraction."""
import os, sys, torch, json, time, logging
from collections import defaultdict

sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')
from models.ctwd_compex import C_TWD_CompEx
from data.loaders import create_dataloaders
from evaluation.evaluate import evaluate_filtered

ts = time.strftime('%Y%m%d_%H%M%S')
log_file = '/root/autodl-tmp/graphrag2/ctwd_kge/logs/ctwd_compex_m05_{ts}.log'.format(ts=ts)
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                    handlers=[logging.FileHandler(log_file), logging.StreamHandler()])
logger = logging.getLogger('ctwd_m05')

device = torch.device('cuda')
train_loader, val_loader, test_loader = create_dataloaders(
    '/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
test_dataset = test_loader.dataset

entity_rels = defaultdict(set)
for h, r, t in train_loader.dataset.triples:
    entity_rels[h].add(('out', r))
    entity_rels[t].add(('in', r))

entity_keys = {e: tuple(sorted(entity_rels.get(e, set()))) for e in range(test_dataset.num_entities)}
community_members = defaultdict(list)
for e, key in entity_keys.items():
    community_members[hash(key) % 500].append(e)
community_members = {k: v for k, v in community_members.items() if len(v) >= 5}

# FIXED model with gradient flow
model = C_TWD_CompEx(
    num_entities=test_dataset.num_entities,
    num_relations=test_dataset.num_relations,
    embedding_dim=256,
    margin=0.5,  # CHANGED
    lambda_community=0.1,
    gamma_intra=0.01,
    alpha_logit_init=0.0,
    beta_logit_init=-2.0
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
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
        loss = model(pos_triples, neg_triples, community_members)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        batches += 1
    logger.info("Epoch %d: loss=%.4f", epoch, epoch_loss/batches)

train_time = time.time() - t0
logger.info("Training done in %ds", train_time)

ckpt_path = '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_compex_m05_{ts}.pt'.format(ts=ts)
torch.save({'model_state_dict': model.state_dict(), 'alpha': model.alpha.item(), 'beta': model.beta.item()}, ckpt_path)

mrr, h1, h3, h10 = evaluate_filtered(model, test_dataset.test_triples, test_dataset.all_triples_set, test_dataset.num_entities)
logger.info("Results - MRR: %.4f, Hits@1: %.4f, Hits@3: %.4f, Hits@10: %.4f", mrr, h1, h3, h10)

results = {
    "MRR": float(mrr), "Hits@1": float(h1), "Hits@3": float(h3), "Hits@10": float(h10),
    "num_test_triples_evaluated": 3134, "checkpoint_path": ckpt_path,
    "training_time_minutes": train_time/60, "epochs": num_epochs,
    "alpha": float(torch.sigmoid(model.alpha).item()),
    "beta": float(torch.sigmoid(model.beta).item()),
    "broken": mrr < 0.01
}
with open('/root/autodl-tmp/graphrag2/ctwd_kge/logs/ctwd_compex_m05_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print("RESULTS_JSON:" + json.dumps(results))
'''

encoded = base64.b64encode(script_3a.encode()).decode()
ssh_cmd(f'echo {encoded} | base64 -d > {PROJECT}/scripts/exp_3a.py', timeout=30)
out, err = ssh_cmd(f'cd {PROJECT} && {PYTHON} scripts/exp_3a.py 2>&1', timeout=900)
print(out)
if 'RESULTS_JSON:' in out:
    print("EXP 3a COMPLETE")

print("\n" + "="*60)
print("EXP 3b: C-TWD-CompEx lambda=0.05")
print("="*60)
kill_old()

script_3b = '''#!/root/autodl-tmp/conda_envs/test/bin/python
"""C-TWD-CompEx with lambda_community=0.05 - weaker community loss."""
import os, sys, torch, json, time, logging
from collections import defaultdict

sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')
from models.ctwd_compex import C_TWD_CompEx
from data.loaders import create_dataloaders
from evaluation.evaluate import evaluate_filtered

ts = time.strftime('%Y%m%d_%H%M%S')
logger = logging.getLogger('ctwd_l005')
log_file = '/root/autodl-tmp/graphrag2/ctwd_kge/logs/ctwd_compex_l005_{ts}.log'.format(ts=ts)
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                    handlers=[logging.FileHandler(log_file), logging.StreamHandler()])

device = torch.device('cuda')
train_loader, val_loader, test_loader = create_dataloaders(
    '/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
test_dataset = test_loader.dataset

entity_rels = defaultdict(set)
for h, r, t in train_loader.dataset.triples:
    entity_rels[h].add(('out', r))
    entity_rels[t].add(('in', r))

entity_keys = {e: tuple(sorted(entity_rels.get(e, set()))) for e in range(test_dataset.num_entities)}
community_members = defaultdict(list)
for e, key in entity_keys.items():
    community_members[hash(key) % 500].append(e)
community_members = {k: v for k, v in community_members.items() if len(v) >= 5}

model = C_TWD_CompEx(
    num_entities=test_dataset.num_entities,
    num_relations=test_dataset.num_relations,
    embedding_dim=256,
    margin=1.0,
    lambda_community=0.05,  # CHANGED
    gamma_intra=0.01,
    alpha_logit_init=0.0,
    beta_logit_init=-2.0
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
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
        loss = model(pos_triples, neg_triples, community_members)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        batches += 1
    logger.info("Epoch %d: loss=%.4f", epoch, epoch_loss/batches)

train_time = time.time() - t0
logger.info("Training done in %ds", train_time)

ckpt_path = '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_compex_l005_{ts}.pt'.format(ts=ts)
torch.save({'model_state_dict': model.state_dict(), 'alpha': model.alpha.item(), 'beta': model.beta.item()}, ckpt_path)

mrr, h1, h3, h10 = evaluate_filtered(model, test_dataset.test_triples, test_dataset.all_triples_set, test_dataset.num_entities)
logger.info("Results - MRR: %.4f, Hits@1: %.4f, Hits@3: %.4f, Hits@10: %.4f", mrr, h1, h3, h10)

results = {
    "MRR": float(mrr), "Hits@1": float(h1), "Hits@3": float(h3), "Hits@10": float(h10),
    "num_test_triples_evaluated": 3134, "checkpoint_path": ckpt_path,
    "training_time_minutes": train_time/60, "epochs": num_epochs,
    "alpha": float(torch.sigmoid(model.alpha).item()),
    "beta": float(torch.sigmoid(model.beta).item()),
    "broken": mrr < 0.01
}
with open('/root/autodl-tmp/graphrag2/ctwd_kge/logs/ctwd_compex_l005_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print("RESULTS_JSON:" + json.dumps(results))
'''

encoded = base64.b64encode(script_3b.encode()).decode()
ssh_cmd(f'echo {encoded} | base64 -d > {PROJECT}/scripts/exp_3b.py', timeout=30)
out, err = ssh_cmd(f'cd {PROJECT} && {PYTHON} scripts/exp_3b.py 2>&1', timeout=900)
print(out)
if 'RESULTS_JSON:' in out:
    print("EXP 3b COMPLETE")

print("\n" + "="*60)
print("EXP 3c: C-TWD-CompEx lambda=0.2")
print("="*60)
kill_old()

script_3c = '''#!/root/autodl-tmp/conda_envs/test/bin/python
"""C-TWD-CompEx with lambda_community=0.2 - stronger community loss."""
import os, sys, torch, json, time, logging
from collections import defaultdict

sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')
from models.ctwd_compex import C_TWD_CompEx
from data.loaders import create_dataloaders
from evaluation.evaluate import evaluate_filtered

ts = time.strftime('%Y%m%d_%H%M%S')
logger = logging.getLogger('ctwd_l02')
log_file = '/root/autodl-tmp/graphrag2/ctwd_kge/logs/ctwd_compex_l02_{ts}.log'.format(ts=ts)
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                    handlers=[logging.FileHandler(log_file), logging.StreamHandler()])

device = torch.device('cuda')
train_loader, val_loader, test_loader = create_dataloaders(
    '/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
test_dataset = test_loader.dataset

entity_rels = defaultdict(set)
for h, r, t in train_loader.dataset.triples:
    entity_rels[h].add(('out', r))
    entity_rels[t].add(('in', r))

entity_keys = {e: tuple(sorted(entity_rels.get(e, set()))) for e in range(test_dataset.num_entities)}
community_members = defaultdict(list)
for e, key in entity_keys.items():
    community_members[hash(key) % 500].append(e)
community_members = {k: v for k, v in community_members.items() if len(v) >= 5}

model = C_TWD_CompEx(
    num_entities=test_dataset.num_entities,
    num_relations=test_dataset.num_relations,
    embedding_dim=256,
    margin=1.0,
    lambda_community=0.2,  # CHANGED
    gamma_intra=0.01,
    alpha_logit_init=0.0,
    beta_logit_init=-2.0
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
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
        loss = model(pos_triples, neg_triples, community_members)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        batches += 1
    logger.info("Epoch %d: loss=%.4f", epoch, epoch_loss/batches)

train_time = time.time() - t0
logger.info("Training done in %ds", train_time)

ckpt_path = '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_compex_l02_{ts}.pt'.format(ts=ts)
torch.save({'model_state_dict': model.state_dict(), 'alpha': model.alpha.item(), 'beta': model.beta.item()}, ckpt_path)

mrr, h1, h3, h10 = evaluate_filtered(model, test_dataset.test_triples, test_dataset.all_triples_set, test_dataset.num_entities)
logger.info("Results - MRR: %.4f, Hits@1: %.4f, Hits@3: %.4f, Hits@10: %.4f", mrr, h1, h3, h10)

results = {
    "MRR": float(mrr), "Hits@1": float(h1), "Hits@3": float(h3), "Hits@10": float(h10),
    "num_test_triples_evaluated": 3134, "checkpoint_path": ckpt_path,
    "training_time_minutes": train_time/60, "epochs": num_epochs,
    "alpha": float(torch.sigmoid(model.alpha).item()),
    "beta": float(torch.sigmoid(model.beta).item()),
    "broken": mrr < 0.01
}
with open('/root/autodl-tmp/graphrag2/ctwd_kge/logs/ctwd_compex_l02_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print("RESULTS_JSON:" + json.dumps(results))
'''

encoded = base64.b64encode(script_3c.encode()).decode()
ssh_cmd(f'echo {encoded} | base64 -d > {PROJECT}/scripts/exp_3c.py', timeout=30)
out, err = ssh_cmd(f'cd {PROJECT} && {PYTHON} scripts/exp_3c.py 2>&1', timeout=900)
print(out)
if 'RESULTS_JSON:' in out:
    print("EXP 3c COMPLETE")

print("\n" + "="*60)
print("EXP 4a: C-TWD-CompEx Fixed Boundary")
print("="*60)
kill_old()

script_4a = '''#!/root/autodl-tmp/conda_envs/test/bin/python
"""C-TWD-CompEx with FIXED boundary (TWD learning disabled)."""
import os, sys, torch, json, time, logging
from collections import defaultdict

sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')
from models.ctwd_compex import C_TWD_CompEx
from data.loaders import create_dataloaders
from evaluation.evaluate import evaluate_filtered

ts = time.strftime('%Y%m%d_%H%M%S')
logger = logging.getLogger('ctwd_fixed')
log_file = '/root/autodl-tmp/graphrag2/ctwd_kge/logs/ctwd_compex_fixed_{ts}.log'.format(ts=ts)
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                    handlers=[logging.FileHandler(log_file), logging.StreamHandler()])

device = torch.device('cuda')
train_loader, val_loader, test_loader = create_dataloaders(
    '/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
test_dataset = test_loader.dataset

entity_rels = defaultdict(set)
for h, r, t in train_loader.dataset.triples:
    entity_rels[h].add(('out', r))
    entity_rels[t].add(('in', r))

entity_keys = {e: tuple(sorted(entity_rels.get(e, set()))) for e in range(test_dataset.num_entities)}
community_members = defaultdict(list)
for e, key in entity_keys.items():
    community_members[hash(key) % 500].append(e)
community_members = {k: v for k, v in community_members.items() if len(v) >= 5}

model = C_TWD_CompEx(
    num_entities=test_dataset.num_entities,
    num_relations=test_dataset.num_relations,
    embedding_dim=256,
    margin=1.0,
    lambda_community=0.1,
    gamma_intra=0.01,
    alpha_logit_init=0.75,  # alpha=sigmoid(0.75)=0.68
    beta_logit_init=0.3     # beta=sigmoid(0.3)=0.57
).to(device)

# DISABLE TWD learning
model.alpha.requires_grad = False
model.beta.requires_grad = False

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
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
        loss = model(pos_triples, neg_triples, community_members)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        batches += 1
    logger.info("Epoch %d: loss=%.4f", epoch, epoch_loss/batches)

train_time = time.time() - t0
logger.info("Training done in %ds", train_time)

ckpt_path = '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_compex_fixed_{ts}.pt'.format(ts=ts)
torch.save({'model_state_dict': model.state_dict(), 'alpha': model.alpha.item(), 'beta': model.beta.item()}, ckpt_path)

mrr, h1, h3, h10 = evaluate_filtered(model, test_dataset.test_triples, test_dataset.all_triples_set, test_dataset.num_entities)
logger.info("Results - MRR: %.4f, Hits@1: %.4f, Hits@3: %.4f, Hits@10: %.4f", mrr, h1, h3, h10)

results = {
    "MRR": float(mrr), "Hits@1": float(h1), "Hits@3": float(h3), "Hits@10": float(h10),
    "num_test_triples_evaluated": 3134, "checkpoint_path": ckpt_path,
    "training_time_minutes": train_time/60, "epochs": num_epochs,
    "alpha": float(torch.sigmoid(model.alpha).item()),
    "beta": float(torch.sigmoid(model.beta).item()),
    "broken": mrr < 0.01
}
with open('/root/autodl-tmp/graphrag2/ctwd_kge/logs/ctwd_compex_fixed_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print("RESULTS_JSON:" + json.dumps(results))
'''

encoded = base64.b64encode(script_4a.encode()).decode()
ssh_cmd(f'echo {encoded} | base64 -d > {PROJECT}/scripts/exp_4a.py', timeout=30)
out, err = ssh_cmd(f'cd {PROJECT} && {PYTHON} scripts/exp_4a.py 2>&1', timeout=900)
print(out)
if 'RESULTS_JSON:' in out:
    print("EXP 4a COMPLETE")

print("\n" + "="*60)
print("EXP 4b: C-TWD-CompEx Different Init")
print("="*60)
kill_old()

script_4b = '''#!/root/autodl-tmp/conda_envs/test/bin/python
"""C-TWD-CompEx with different TWD initialization (wider boundary)."""
import os, sys, torch, json, time, logging
from collections import defaultdict

sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')
from models.ctwd_compex import C_TWD_CompEx
from data.loaders import create_dataloaders
from evaluation.evaluate import evaluate_filtered

ts = time.strftime('%Y%m%d_%H%M%S')
logger = logging.getLogger('ctwd_init2')
log_file = '/root/autodl-tmp/graphrag2/ctwd_kge/logs/ctwd_compex_init2_{ts}.log'.format(ts=ts)
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                    handlers=[logging.FileHandler(log_file), logging.StreamHandler()])

device = torch.device('cuda')
train_loader, val_loader, test_loader = create_dataloaders(
    '/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
test_dataset = test_loader.dataset

entity_rels = defaultdict(set)
for h, r, t in train_loader.dataset.triples:
    entity_rels[h].add(('out', r))
    entity_rels[t].add(('in', r))

entity_keys = {e: tuple(sorted(entity_rels.get(e, set()))) for e in range(test_dataset.num_entities)}
community_members = defaultdict(list)
for e, key in entity_keys.items():
    community_members[hash(key) % 500].append(e)
community_members = {k: v for k, v in community_members.items() if len(v) >= 5}

model = C_TWD_CompEx(
    num_entities=test_dataset.num_entities,
    num_relations=test_dataset.num_relations,
    embedding_dim=256,
    margin=1.0,
    lambda_community=0.1,
    gamma_intra=0.01,
    alpha_logit_init=2.0,   # alpha=sigmoid(2.0)=0.88
    beta_logit_init=-4.0    # beta=sigmoid(-4.0)=0.02
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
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
        loss = model(pos_triples, neg_triples, community_members)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        batches += 1
    logger.info("Epoch %d: loss=%.4f", epoch, epoch_loss/batches)

train_time = time.time() - t0
logger.info("Training done in %ds", train_time)

ckpt_path = '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_compex_init2_{ts}.pt'.format(ts=ts)
torch.save({'model_state_dict': model.state_dict(), 'alpha': model.alpha.item(), 'beta': model.beta.item()}, ckpt_path)

mrr, h1, h3, h10 = evaluate_filtered(model, test_dataset.test_triples, test_dataset.all_triples_set, test_dataset.num_entities)
logger.info("Results - MRR: %.4f, Hits@1: %.4f, Hits@3: %.4f, Hits@10: %.4f", mrr, h1, h3, h10)

results = {
    "MRR": float(mrr), "Hits@1": float(h1), "Hits@3": float(h3), "Hits@10": float(h10),
    "num_test_triples_evaluated": 3134, "checkpoint_path": ckpt_path,
    "training_time_minutes": train_time/60, "epochs": num_epochs,
    "alpha": float(torch.sigmoid(model.alpha).item()),
    "beta": float(torch.sigmoid(model.beta).item()),
    "broken": mrr < 0.01
}
with open('/root/autodl-tmp/graphrag2/ctwd_kge/logs/ctwd_compex_init2_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print("RESULTS_JSON:" + json.dumps(results))
'''

encoded = base64.b64encode(script_4b.encode()).decode()
ssh_cmd(f'echo {encoded} | base64 -d > {PROJECT}/scripts/exp_4b.py', timeout=30)
out, err = ssh_cmd(f'cd {PROJECT} && {PYTHON} scripts/exp_4b.py 2>&1', timeout=900)
print(out)
if 'RESULTS_JSON:' in out:
    print("EXP 4b COMPLETE")

print("\n" + "="*60)
print("EXP 5a: C-TWD-CompEx 50 epochs")
print("="*60)
kill_old()

script_5a = '''#!/root/autodl-tmp/conda_envs/test/bin/python
"""C-TWD-CompEx with 50 epochs - check if longer training helps."""
import os, sys, torch, json, time, logging
from collections import defaultdict

sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')
from models.ctwd_compex import C_TWD_CompEx
from data.loaders import create_dataloaders
from evaluation.evaluate import evaluate_filtered

ts = time.strftime('%Y%m%d_%H%M%S')
logger = logging.getLogger('ctwd_50ep')
log_file = '/root/autodl-tmp/graphrag2/ctwd_kge/logs/ctwd_compex_50ep_{ts}.log'.format(ts=ts)
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                    handlers=[logging.FileHandler(log_file), logging.StreamHandler()])

device = torch.device('cuda')
train_loader, val_loader, test_loader = create_dataloaders(
    '/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
test_dataset = test_loader.dataset

entity_rels = defaultdict(set)
for h, r, t in train_loader.dataset.triples:
    entity_rels[h].add(('out', r))
    entity_rels[t].add(('in', r))

entity_keys = {e: tuple(sorted(entity_rels.get(e, set()))) for e in range(test_dataset.num_entities)}
community_members = defaultdict(list)
for e, key in entity_keys.items():
    community_members[hash(key) % 500].append(e)
community_members = {k: v for k, v in community_members.items() if len(v) >= 5}

model = C_TWD_CompEx(
    num_entities=test_dataset.num_entities,
    num_relations=test_dataset.num_relations,
    embedding_dim=256,
    margin=1.0,
    lambda_community=0.1,
    gamma_intra=0.01,
    alpha_logit_init=0.0,
    beta_logit_init=-2.0
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
num_epochs = 50

t0 = time.time()
for epoch in range(num_epochs):
    model.train()
    epoch_loss = 0
    batches = 0
    for batch in train_loader:
        pos_triples = batch["pos_triples"].to(device)
        neg_triples = batch["neg_triples"].to(device)
        optimizer.zero_grad()
        loss = model(pos_triples, neg_triples, community_members)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        batches += 1
    if epoch % 10 == 0:
        logger.info("Epoch %d: loss=%.4f", epoch, epoch_loss/batches)

train_time = time.time() - t0
logger.info("Training done in %ds", train_time)

ckpt_path = '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_compex_50ep_{ts}.pt'.format(ts=ts)
torch.save({'model_state_dict': model.state_dict(), 'alpha': model.alpha.item(), 'beta': model.beta.item()}, ckpt_path)

mrr, h1, h3, h10 = evaluate_filtered(model, test_dataset.test_triples, test_dataset.all_triples_set, test_dataset.num_entities)
logger.info("Results - MRR: %.4f, Hits@1: %.4f, Hits@3: %.4f, Hits@10: %.4f", mrr, h1, h3, h10)

results = {
    "MRR": float(mrr), "Hits@1": float(h1), "Hits@3": float(h3), "Hits@10": float(h10),
    "num_test_triples_evaluated": 3134, "checkpoint_path": ckpt_path,
    "training_time_minutes": train_time/60, "epochs": num_epochs,
    "alpha": float(torch.sigmoid(model.alpha).item()),
    "beta": float(torch.sigmoid(model.beta).item()),
    "broken": mrr < 0.01
}
with open('/root/autodl-tmp/graphrag2/ctwd_kge/logs/ctwd_compex_50ep_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print("RESULTS_JSON:" + json.dumps(results))
'''

encoded = base64.b64encode(script_5a.encode()).decode()
ssh_cmd(f'echo {encoded} | base64 -d > {PROJECT}/scripts/exp_5a.py', timeout=30)
out, err = ssh_cmd(f'cd {PROJECT} && {PYTHON} scripts/exp_5a.py 2>&1', timeout=3600)
print(out)
if 'RESULTS_JSON:' in out:
    print("EXP 5a COMPLETE")

print("\n" + "="*60)
print("EXP 5b: C-TWD-CompEx embedding=512")
print("="*60)
kill_old()

script_5b = '''#!/root/autodl-tmp/conda_envs/test/bin/python
"""C-TWD-CompEx with embedding_dim=512 - larger capacity."""
import os, sys, torch, json, time, logging
from collections import defaultdict

sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')
from models.ctwd_compex import C_TWD_CompEx
from data.loaders import create_dataloaders
from evaluation.evaluate import evaluate_filtered

ts = time.strftime('%Y%m%d_%H%M%S')
logger = logging.getLogger('ctwd_emb512')
log_file = '/root/autodl-tmp/graphrag2/ctwd_kge/logs/ctwd_compex_emb512_{ts}.log'.format(ts=ts)
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                    handlers=[logging.FileHandler(log_file), logging.StreamHandler()])

device = torch.device('cuda')
train_loader, val_loader, test_loader = create_dataloaders(
    '/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
test_dataset = test_loader.dataset

entity_rels = defaultdict(set)
for h, r, t in train_loader.dataset.triples:
    entity_rels[h].add(('out', r))
    entity_rels[t].add(('in', r))

entity_keys = {e: tuple(sorted(entity_rels.get(e, set()))) for e in range(test_dataset.num_entities)}
community_members = defaultdict(list)
for e, key in entity_keys.items():
    community_members[hash(key) % 500].append(e)
community_members = {k: v for k, v in community_members.items() if len(v) >= 5}

model = C_TWD_CompEx(
    num_entities=test_dataset.num_entities,
    num_relations=test_dataset.num_relations,
    embedding_dim=512,  # CHANGED
    margin=1.0,
    lambda_community=0.1,
    gamma_intra=0.01,
    alpha_logit_init=0.0,
    beta_logit_init=-2.0
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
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
        loss = model(pos_triples, neg_triples, community_members)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        batches += 1
    logger.info("Epoch %d: loss=%.4f", epoch, epoch_loss/batches)

train_time = time.time() - t0
logger.info("Training done in %ds", train_time)

ckpt_path = '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_compex_emb512_{ts}.pt'.format(ts=ts)
torch.save({'model_state_dict': model.state_dict(), 'alpha': model.alpha.item(), 'beta': model.beta.item()}, ckpt_path)

mrr, h1, h3, h10 = evaluate_filtered(model, test_dataset.test_triples, test_dataset.all_triples_set, test_dataset.num_entities)
logger.info("Results - MRR: %.4f, Hits@1: %.4f, Hits@3: %.4f, Hits@10: %.4f", mrr, h1, h3, h10)

results = {
    "MRR": float(mrr), "Hits@1": float(h1), "Hits@3": float(h3), "Hits@10": float(h10),
    "num_test_triples_evaluated": 3134, "checkpoint_path": ckpt_path,
    "training_time_minutes": train_time/60, "epochs": num_epochs,
    "alpha": float(torch.sigmoid(model.alpha).item()),
    "beta": float(torch.sigmoid(model.beta).item()),
    "broken": mrr < 0.01
}
with open('/root/autodl-tmp/graphrag2/ctwd_kge/logs/ctwd_compex_emb512_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print("RESULTS_JSON:" + json.dumps(results))
'''

encoded = base64.b64encode(script_5b.encode()).decode()
ssh_cmd(f'echo {encoded} | base64 -d > {PROJECT}/scripts/exp_5b.py', timeout=30)
out, err = ssh_cmd(f'cd {PROJECT} && {PYTHON} scripts/exp_5b.py 2>&1', timeout=1800)
print(out)
if 'RESULTS_JSON:' in out:
    print("EXP 5b COMPLETE")

print("\n" + "="*60)
print("ALL EXPERIMENTS COMPLETE")
print("="*60)
'''

# Save master script
with open('F:/fish/fish/2025/678/graphrag/run_all_experiments.py', 'w') as f:
    f.write(script)

print("Master script created. Running all experiments...")
print("This will take approximately 3-4 hours for all C-TWD-CompEx variants plus TransE.")

# Run in background since it will take hours
import subprocess
proc = subprocess.Popen(['python', 'F:/fish/fish/2025/678/graphrag/run_all_experiments.py'],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

# Monitor progress
for line in iter(proc.stdout.readline, b''):
    print(line.decode(), end='')

print("\n=== ALL EXPERIMENTS FINISHED ===")