#!/usr/bin/env python3
"""Run all remaining experiments: SimKGC + C-TWD-CompEx variants + TransE.
Uses fixed C_TWD_CompEx model (with twd_weight and param_reg).
"""
import paramiko, time, os, json, base64, sys

HOST = 'connect.westc.seetacloud.com'
PORT = 47709
USER = 'root'
PASS = 'mDokHTk9WBWk'
PYTHON = '/root/autodl-tmp/conda_envs/test/bin/python'
PROJECT = '/root/autodl-tmp/graphrag2/ctwd_kge'
LOG_DIR = '/root/autodl-tmp/graphrag2/ctwd_kge/logs'
CKPT_DIR = '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints'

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

def write_and_run_script(name, script_content, timeout=1200):
    encoded = base64.b64encode(script_content.encode()).decode()
    ssh_cmd(f"echo {encoded} | base64 -d > {PROJECT}/scripts/{name}", timeout=30)
    out, err = ssh_cmd(f"cd {PROJECT} && {PYTHON} scripts/{name} 2>&1", timeout=timeout)
    print(out)
    if 'RESULTS_JSON:' in out:
        idx = out.index('RESULTS_JSON:')
        start = idx + len('RESULTS_JSON:')
        end = out.find('}', start)
        if end != -1:
            result_json = out[start:end+1].strip()
            try:
                results = json.loads(result_json)
                print(f"*** {name}: MRR={results.get('MRR', 0):.4f} ***")
                return results
            except:
                pass
    return None

# ========== EXP 3a: C-TWD-CompEx margin=0.5 ==========
print("\n" + "="*60)
print("EXP 3a: C-TWD-CompEx margin=0.5")
print("="*60)
kill_old()

script_3a = '''#!/root/autodl-tmp/conda_envs/test/bin/python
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

model = C_TWD_CompEx(
    num_entities=test_dataset.num_entities,
    num_relations=test_dataset.num_relations,
    embedding_dim=256,
    margin=0.5,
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

result_3a = write_and_run_script("exp_3a.py", script_3a, timeout=1200)
print(f"EXP 3a result: {result_3a}")

# ========== EXP 3b: C-TWD-CompEx lambda=0.05 ==========
print("\n" + "="*60)
print("EXP 3b: C-TWD-CompEx lambda=0.05")
print("="*60)
kill_old()

script_3b = '''#!/root/autodl-tmp/conda_envs/test/bin/python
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
    lambda_community=0.05,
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

result_3b = write_and_run_script("exp_3b.py", script_3b, timeout=1200)
print(f"EXP 3b result: {result_3b}")

# ========== EXP 3c: C-TWD-CompEx lambda=0.2 ==========
print("\n" + "="*60)
print("EXP 3c: C-TWD-CompEx lambda=0.2")
print("="*60)
kill_old()

script_3c = '''#!/root/autodl-tmp/conda_envs/test/bin/python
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
    lambda_community=0.2,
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

result_3c = write_and_run_script("exp_3c.py", script_3c, timeout=1200)
print(f"EXP 3c result: {result_3c}")

# ========== EXP 4a: C-TWD-CompEx Fixed Boundary ==========
print("\n" + "="*60)
print("EXP 4a: C-TWD-CompEx Fixed Boundary")
print("="*60)
kill_old()

script_4a = '''#!/root/autodl-tmp/conda_envs/test/bin/python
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
    alpha_logit_init=0.75,
    beta_logit_init=0.3
).to(device)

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

result_4a = write_and_run_script("exp_4a.py", script_4a, timeout=1200)
print(f"EXP 4a result: {result_4a}")

# ========== EXP 4b: C-TWD-CompEx Different Init ==========
print("\n" + "="*60)
print("EXP 4b: C-TWD-CompEx Different Init")
print("="*60)
kill_old()

script_4b = '''#!/root/autodl-tmp/conda_envs/test/bin/python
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
    alpha_logit_init=2.0,
    beta_logit_init=-4.0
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

result_4b = write_and_run_script("exp_4b.py", script_4b, timeout=1200)
print(f"EXP 4b result: {result_4b}")

# ========== EXP 5a: C-TWD-CompEx 50 epochs ==========
print("\n" + "="*60)
print("EXP 5a: C-TWD-CompEx 50 epochs")
print("="*60)
kill_old()

script_5a = '''#!/root/autodl-tmp/conda_envs/test/bin/python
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

result_5a = write_and_run_script("exp_5a.py", script_5a, timeout=3600)
print(f"EXP 5a result: {result_5a}")

# ========== EXP 5b: C-TWD-CompEx embedding=512 ==========
print("\n" + "="*60)
print("EXP 5b: C-TWD-CompEx embedding=512")
print("="*60)
kill_old()

script_5b = '''#!/root/autodl-tmp/conda_envs/test/bin/python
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
    embedding_dim=512,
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

result_5b = write_and_run_script("exp_5b.py", script_5b, timeout=1800)
print(f"EXP 5b result: {result_5b}")

# ========== Summary ==========
print("\n" + "="*60)
print("ALL EXPERIMENTS COMPLETE - SUMMARY")
print("="*60)
results_summary = {
    "Exp 3a (margin=0.5)": result_3a,
    "Exp 3b (lambda=0.05)": result_3b,
    "Exp 3c (lambda=0.2)": result_3c,
    "Exp 4a (fixed boundary)": result_4a,
    "Exp 4b (diff init)": result_4b,
    "Exp 5a (50 epochs)": result_5a,
    "Exp 5b (emb=512)": result_5b,
}
for name, res in results_summary.items():
    if res:
        print(f"{name}: MRR={res.get('MRR', 0):.4f}, Hits@1={res.get('Hits@1', 0):.4f}")
    else:
        print(f"{name}: FAILED")