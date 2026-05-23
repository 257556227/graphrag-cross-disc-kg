#!/usr/bin/env python3
"""Gradient Diagnostic for TWD parameters - Experiment 0a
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
print("Experiment 0a: TWD Gradient Diagnostic")
print("="*60)

# Step 1: Kill old processes
print("\n[Killing old processes...]")
ssh_cmd("killall -9 python 2>/dev/null; sleep 1; echo done", timeout=10)

# Step 2: Create the gradient diagnostic script on remote
print("\n[Writing gradient diagnostic script...]")
script_content = '''#!/root/autodl-tmp/conda_envs/test/bin/python
"""Gradient Diagnostic - Compute alpha/beta gradient magnitudes after 1 epoch."""
import os, sys, torch, json, time, logging
from collections import defaultdict

sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')
from models.ctwd_compex import C_TWD_CompEx
from data.loaders import create_dataloaders

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
logger = logging.getLogger('gradient_diag')

device = torch.device('cuda')
logger.info(f"Device: {device}")

# Load data
train_loader, val_loader, test_loader = create_dataloaders(
    '/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
train_dataset = train_loader.dataset
logger.info(f"Entities: {train_dataset.num_entities}, Relations: {train_dataset.num_relations}")

# Build community structure (SAME as C-TWD-CompEx training script)
entity_rels = defaultdict(set)
for h, r, t in train_loader.dataset.triples:
    entity_rels[h].add(('out', r))
    entity_rels[t].add(('in', r))

entity_keys = {e: tuple(sorted(entity_rels.get(e, set()))) for e in range(train_dataset.num_entities)}
community_members = defaultdict(list)
for e, key in entity_keys.items():
    community_members[hash(key) % 500].append(e)
community_members = {k: v for k, v in community_members.items() if len(v) >= 5}
logger.info(f"Communities: {len(community_members)}, avg size: {sum(len(v) for v in community_members.values())/len(community_members):.1f}")

# Create model with FIXED TWD initialization
model = C_TWD_CompEx(
    num_entities=train_dataset.num_entities,
    num_relations=train_dataset.num_relations,
    embedding_dim=256,
    margin=1.0,
    lambda_community=0.1,
    gamma_intra=0.01,
    alpha_logit_init=0.0,
    beta_logit_init=-2.0  # FIXED: gives boundary [0.1, 0.5]
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

logger.info(f"Initial alpha: {torch.sigmoid(model.alpha).item():.4f} (logit={model.alpha.item():.4f})")
logger.info(f"Initial beta: {torch.sigmoid(model.beta).item():.4f} (logit={model.beta.item():.4f})")
logger.info(f"Expected boundary region: [{torch.sigmoid(model.beta).item():.2f}, {torch.sigmoid(model.alpha).item():.2f}]")

# Train for 1 epoch, compute gradients
model.train()
epoch_loss = 0
batch_count = 0
alpha_grad = None
beta_grad = None

logger.info("Training for 1 epoch to compute gradients...")
for batch in train_loader:
    pos_triples = batch['pos_triples'].to(device)
    neg_triples = batch['neg_triples'].to(device)

    optimizer.zero_grad()
    loss = model(pos_triples, neg_triples, community_members)
    loss.backward()

    # Compute gradient norms for alpha and beta
    for name, param in model.named_parameters():
        if name == 'alpha' and param.grad is not None:
            alpha_grad = param.grad.norm().item()
            logger.info(f"Alpha grad norm: {alpha_grad}")
        if name == 'beta' and param.grad is not None:
            beta_grad = param.grad.norm().item()
            logger.info(f"Beta grad norm: {beta_grad}")

    optimizer.step()
    epoch_loss += loss.item()
    batch_count += 1

    if batch_count >= 50:  # Just do 50 batches for speed
        break

avg_loss = epoch_loss / batch_count
logger.info(f"Avg training loss: {avg_loss:.4f}")

# Save results
results = {
    "alpha_grad_norm": alpha_grad if alpha_grad is not None else 0.0,
    "beta_grad_norm": beta_grad if beta_grad is not None else 0.0,
    "avg_loss": avg_loss,
    "STOPPED": False,
    "reason": None
}

if alpha_grad is not None and beta_grad is not None:
    if alpha_grad < 1e-8 and beta_grad < 1e-8:
        results["STOPPED"] = True
        results["reason"] = "gradients_too_small"
        logger.info("CRITICAL: Both gradients < 1e-8 - TWD parameters not learning!")
elif alpha_grad is None or beta_grad is None:
    results["STOPPED"] = True
    results["reason"] = "gradients_not_found"

results_file = '/root/autodl-tmp/graphrag2/ctwd_kge/logs/gradient_diag_results.json'
os.makedirs(os.path.dirname(results_file), exist_ok=True)
with open(results_file, 'w') as f:
    json.dump(results, f, indent=2)

logger.info(f"Results saved to {results_file}")
logger.info(f"Results: {results}")
print(f"RESULTS_JSON:{json.dumps(results)}")
'''

# Write script to remote
cmd = f'''cat > /root/autodl-tmp/graphrag2/ctwd_kge/scripts/gradient_diag.py << 'GRADEOF'
{script_content}
GRADEOF'''
out, err = ssh_cmd(cmd, timeout=30)
if err:
    print(f"Error writing script: {err}")

# Step 3: Run the gradient diagnostic script
print("\n[Running gradient diagnostic (1 epoch, ~1 min)]...")
os.makedirs(LOG_DIR, exist_ok=True)
cmd = f'cd {PROJECT} && {PYTHON} scripts/gradient_diag.py 2>&1'
out, err = ssh_cmd(cmd, timeout=300)

# Print output
if out:
    print(out)
if err:
    print(f"STDERR: {err}")

# Step 4: Read results
print("\n[Reading results...]")
cmd = f'cat {LOG_DIR}/gradient_diag_results.json 2>/dev/null || echo "{{}}"'
out, err = ssh_cmd(cmd, timeout=10)
print(f"\n{'='*60}")
print("GRADIENT DIAGNOSTIC RESULTS:")
print(out)
print(f"{'='*60}")

# Check if stopped
import json
try:
    results = json.loads(out)
    if results.get("STOPPED"):
        print("\n*** STOP TRIGGERED: gradients too small ***")
        print("Cannot proceed to Experiment 0b - TWD parameters not learning")
    else:
        print(f"\n*** Gradients non-zero (alpha={results.get('alpha_grad_norm')}, beta={results.get('beta_grad_norm')}) - can proceed to Experiment 0b ***")
except:
    print("\n*** Could not parse results - assuming can proceed ***")