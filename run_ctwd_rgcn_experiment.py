#!/usr/bin/env python3
"""Execute C-TWD-RGCN experiment on remote GPU server via SSH."""
import paramiko
import time
import sys

HOST = 'connect.westc.seetacloud.com'
PORT = 47709
USER = 'root'
PASS = 'mDokHTk9WBWk'
PYTHON = '/root/autodl-tmp/conda_envs/test/bin/python'
PROJECT = '/root/autodl-tmp/graphrag2/ctwd_kge'

def ssh_exec(client, cmd, timeout=30):
    """Execute command and return output."""
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    time.sleep(1)
    return stdout.read().decode(), stderr.read().decode()

# Connect to remote server
print("Connecting to remote server...")
client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASS, timeout=30)
print("Connected.")

# Kill old processes
print("Killing old processes...")
out, err = ssh_exec(client, "killall -9 python 2>/dev/null; sleep 1; echo done", timeout=10)
print(out.strip())

# Create C-TWD-RGCN training script on server
script = '''cat > /root/autodl-tmp/graphrag2/ctwd_kge/scripts/train_ctwd_rgcn.py << 'SCRIPT'
#!/root/autodl-tmp/conda_envs/test/bin/python
"""Train C-TWD-RGCN (R-GCN base + Community Loss + TWD Loss) for 15 epochs on WN18RR."""
import os, sys, torch, json, time, logging, numpy as np
from collections import defaultdict

sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')

ts = time.strftime('%Y%m%d_%H%M%S')
log_file = f'/root/autodl-tmp/graphrag2/ctwd_kge/logs/ctwd_rgcn_15ep_{ts}.log'
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                    handlers=[logging.FileHandler(log_file), logging.StreamHandler()])
logger = logging.getLogger('ctwd_rgcn')

device = torch.device('cuda')
logger.info("="*60)
logger.info("C-TWD-RGCN (R-GCN base) - 15 epochs")
logger.info("Config: embedding_dim=256, lambda_community=0.1, gamma_intra=0.01")
logger.info("Config: alpha_logit_init=0.0, beta_logit_init=-2.0")
logger.info("="*60)

from data.loaders import create_dataloaders
from evaluation.evaluate import evaluate_filtered

train_loader, val_loader, test_loader = create_dataloaders(
    '/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
test_dataset = test_loader.dataset
logger.info(f"Entities: {test_dataset.num_entities}, Relations: {test_dataset.num_relations}")
logger.info(f"Test triples: {len(test_dataset.test_triples)}")

# Build graph for R-GCN
train_triples = test_dataset.train_triples

from collections import defaultdict
adj_list = defaultdict(list)
rel_list = defaultdict(list)
for (h, r, t) in train_triples:
    adj_list[h].append(t)
    rel_list[h].append(r)
    adj_list[t].append(h)
    rel_list[t].append(r + test_dataset.num_relations)

edge_idx_list = []
edge_type_list = []
for src, dsts in adj_list.items():
    for i, dst in enumerate(dsts):
        edge_idx_list.append([src, dst])
        edge_type_list.append(rel_list[src][i])
edge_idx = torch.tensor(edge_idx_list, dtype=torch.long).t().contiguous().to(device)
edge_type = torch.tensor(edge_type_list, dtype=torch.long).to(device)
num_relations = test_dataset.num_relations * 2

logger.info(f"Graph: {edge_idx.shape[1]} edges, {num_relations} relation types")

from models import R_GCN
model = R_GCN(
    num_entities=test_dataset.num_entities,
    num_relations=test_dataset.num_relations,
    embedding_dim=256,
    loss_type='twd',
    margin=1.0,
    lambda_community=0.1,
    gamma_intra=0.01,
    alpha_logit_init=0.0,
    beta_logit_init=-2.0
).to(device)

from torch.optim import Adam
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
    test_dataset.all_triples_set,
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
SCRIPT
'''

print("Creating training script on server...")
out, err = ssh_exec(client, script, timeout=30)
if err: print(f"Error: {err}")

# Verify script
out, _ = ssh_exec(client, f"wc -l {PROJECT}/scripts/train_ctwd_rgcn.py", timeout=10)
print(f"Script created: {out.strip()} lines")

# Run training
print("\n=== Starting C-TWD-RGCN Training (15 epochs) ===")
start_time = time.time()

stdin, stdout, stderr = client.exec_command(
    f'cd {PROJECT} && {PYTHON} scripts/train_ctwd_rgcn.py 2>&1',
    timeout=1200
)

# Read output
output = ""
while True:
    if stdout.channel.recv_ready():
        chunk = stdout.recv(65536).decode('utf-8', errors='replace')
        print(chunk, end='', flush=True)
        output += chunk
    if stderr.channel.recv_ready():
        chunk = stderr.recv(65536).decode('utf-8', errors='replace')
        print(chunk, end='', flush=True)
        output += chunk
    if stdout.channel.exit_status_ready() and stderr.channel.exit_status_ready():
        time.sleep(1)
        while stdout.channel.recv_ready():
            chunk = stdout.recv(65536).decode('utf-8', errors='replace')
            print(chunk, end='')
            output += chunk
        while stderr.channel.recv_ready():
            chunk = stderr.recv(65536).decode('utf-8', errors='replace')
            print(chunk, end='')
            output += chunk
        break
    time.sleep(0.5)

train_time = time.time() - start_time
print(f"\n=== Training completed in {train_time:.0f}s ===")

# Fetch results file
out, _ = ssh_exec(client, f"ls -lt {PROJECT}/logs/ctwd_rgcn_15ep*results.json 2>/dev/null | head -1", timeout=10)
if out.strip():
    fname = out.strip().split()[-1]
    res_out, _ = ssh_exec(client, f"cat {fname}", timeout=10)
    print(f"\n{'='*60}")
    print("C-TWD-RGCN Results (15 epochs, unified config):")
    print(res_out)
    print(f"{'='*60}")
else:
    # Extract results from output
    for line in output.split('\n'):
        if 'RESULTS_JSON:' in line:
            result_json = line.split('RESULTS_JSON:')[1].strip()
            print(f"\n{'='*60}")
            print("C-TWD-RGCN Results (15 epochs, unified config):")
            try:
                results = json.loads(result_json)
                print(f"- MRR: {results['MRR']:.4f}")
                print(f"- Hits@1: {results['Hits@1']:.4f}")
                print(f"- Hits@3: {results['Hits@3']:.4f}")
                print(f"- Hits@10: {results['Hits@10']:.4f}")
                print(f"- Training time: {results['training_time_minutes']:.1f} minutes")
            except:
                print(result_json)
            print(f"{'='*60}")
            break
    else:
        print("No results found - check log output above")

client.close()