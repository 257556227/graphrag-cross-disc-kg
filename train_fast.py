#!/usr/bin/env python3
"""Train C-TWD-KGE with synthetic communities - 15 epochs version."""
import paramiko, time

HOST = 'connect.westc.seetacloud.com'
PORT = 47709
USER = 'root'
PASS = 'mDokHTk9WBWk'
PROJECT = '/root/autodl-tmp/graphrag2/ctwd_kge'
PYTHON = '/root/autodl-tmp/conda_envs/test/bin/python'

def ssh_cmd(cmd, timeout=30):
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(HOST, port=PORT, username=USER, password=PASS, timeout=15)
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    time.sleep(2)
    out = stdout.read().decode()
    err = stderr.read().decode()
    client.close()
    return out, err

# Kill old processes
print("Killing old processes...")
ssh_cmd("killall -9 python 2>/dev/null; sleep 1; echo done", timeout=10)

# Write the training script
print("Writing training script...")
create_train = '''cat > /root/autodl-tmp/graphrag2/ctwd_kge/scripts/train_ctwd_fast.py << 'TRAIN'
#!/root/autodl-tmp/conda_envs/test/bin/python
"""C-TWD-KGE with relation-based synthetic communities - 15 epochs."""
import os, sys, torch, json, time, logging
from collections import defaultdict

sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')
from models import C_TWD_KGE
from data.loaders import create_dataloaders
from training.train_loop import train_loop
from evaluation.evaluate import evaluate_filtered

ts = time.strftime('%Y%m%d_%H%M%S')
log_dir = '/root/autodl-tmp/graphrag2/ctwd_kge/logs'
os.makedirs(log_dir, exist_ok=True)
log_file = f'{log_dir}/ctwd_kge_{ts}.log'

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(message)s',
    handlers=[logging.FileHandler(log_file), logging.StreamHandler()]
)
logger = logging.getLogger('ctwd_kge')

device = torch.device('cuda')
logger.info("="*60)
logger.info("C-TWD-KGE Training - 15 epochs, synthetic communities")
logger.info(f"Log: {log_file}")
logger.info("="*60)
logger.info(f"Device: {device}")

# Load data
train_loader, val_loader, test_loader = create_dataloaders(
    '/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
test_dataset = test_loader.dataset
logger.info(f"Entities: {test_dataset.num_entities}, Relations: {test_dataset.num_relations}")
logger.info(f"Train: {len(train_loader.dataset)}, Test: {len(test_dataset.test_triples)}")

# Generate relation-based communities
logger.info("Generating relation-based communities...")
entity_rels = defaultdict(set)
for h, r, t in train_loader.dataset.triples:
    entity_rels[h].add(('out', r))
    entity_rels[t].add(('in', r))

entity_keys = {}
for e in range(test_dataset.num_entities):
    rels = tuple(sorted(entity_rels.get(e, set())))
    entity_keys[e] = rels

community_members = defaultdict(list)
for e, key in entity_keys.items():
    comm_id = hash(key) % 500
    community_members[comm_id].append(e)

community_members = {k: v for k, v in community_members.items() if len(v) >= 5}
logger.info(f"Communities: {len(community_members)}, avg size: {sum(len(v) for v in community_members.values())/len(community_members):.1f}")

# Save community mapping
with open(f'{log_dir}/communities.json', 'w') as f:
    json.dump({str(k): v for k, v in community_members.items()}, f)

# Create model
logger.info("Creating C-TWD-KGE (margin=1.0, lambda_community=0.1)...")
model = C_TWD_KGE(
    num_entities=test_dataset.num_entities,
    num_relations=test_dataset.num_relations,
    embedding_dim=256,
    margin=1.0,
    lambda_community=0.1,
    gamma_intra=0.01,
    alpha_logit_init=0.0,
    beta_logit_init=0.0
).to(device)

logger.info(f"Params: {sum(p.numel() for p in model.parameters())}")
logger.info(f"Initial alpha: {model.alpha.item():.4f}, beta: {model.beta.item():.4f}")

# Train
logger.info("Starting training (15 epochs max)...")
t0 = time.time()
config = {
    'learning_rate': 0.001,
    'num_epochs': 15,
    'eval_freq': 10,
    'grad_clip': 1.0,
    'weight_decay': 0.0,
    'lr_patience': 8,
    'early_stop_patience': 10,
    'use_amp': False
}
model, best_val = train_loop(
    model, train_loader, val_loader, config, device,
    logger=logger,
    community_members=community_members,
    lambda_community=0.1
)
train_time = time.time() - t0
logger.info(f"Training done in {train_time:.0f}s. Best val loss: {best_val:.4f}")
logger.info(f"Final alpha: {model.alpha.item():.4f}, beta: {model.beta.item():.4f}")

# Save checkpoint
os.makedirs('/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints', exist_ok=True)
torch.save({
    'model_state_dict': model.state_dict(),
    'val_loss': best_val,
    'alpha': model.alpha.item(),
    'beta': model.beta.item()
}, f'/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_kge_{ts}.pt')

# Evaluate
logger.info("Evaluating on 500 test triples...")
eval_triples = test_dataset.test_triples[:500]
t1 = time.time()
mrr, h1, h3, h10 = evaluate_filtered(model, eval_triples,
                                       test_dataset.all_triples_set, test_dataset.num_entities)
logger.info(f"Eval time: {time.time()-t1:.0f}s")
logger.info(f"Results - MRR: {mrr:.4f}, Hits@1: {h1:.4f}, Hits@3: {h3:.4f}, Hits@10: {h10:.4f}")

# Save results
results = {
    'MRR': mrr, 'Hits@1': h1, 'Hits@3': h3, 'Hits@10': h10,
    'val_loss': best_val, 'alpha': model.alpha.item(), 'beta': model.beta.item(),
    'train_time': train_time, 'margin': 1.0, 'lambda_community': 0.1,
    'num_communities': len(community_members), 'log_file': log_file
}
with open(f'{log_dir}/ctwd_results.json', 'w') as f:
    json.dump(results, f, indent=2)

# Comparison
baseline = {
    'TransE': {'MRR': 0.160, 'Hits@1': 0.044, 'Hits@3': 0.210, 'Hits@10': 0.394},
    'RotatE': {'MRR': 0.184, 'Hits@1': 0.100, 'Hits@3': 0.212, 'Hits@10': 0.332},
    'CompEx': {'MRR': 0.418, 'Hits@1': 0.384, 'Hits@3': 0.440, 'Hits@10': 0.482},
    'R-GCN': {'MRR': 0.184, 'Hits@1': 0.052, 'Hits@3': 0.260, 'Hits@10': 0.462},
    'C-TWD-KGE': {'MRR': mrr, 'Hits@1': h1, 'Hits@3': h3, 'Hits@10': h10}
}
logger.info("\\n" + "="*70)
logger.info("FINAL COMPARISON TABLE (WN18RR, 500 test triples)")
logger.info("="*70)
logger.info(f"{'Model':<12} {'MRR':>10} {'Hits@1':>10} {'Hits@3':>10} {'Hits@10':>10}")
logger.info("-"*70)
for name, m in baseline.items():
    logger.info(f"{name:<12} {m['MRR']:>10.4f} {m['Hits@1']:>10.4f} {m['Hits@3']:>10.4f} {m['Hits@10']:>10.4f}")
logger.info("="*70)
logger.info(f"Log: {log_file}")
TRAIN
echo "Script written"'''

out, err = ssh_cmd(create_train, timeout=15)
print(out.strip())

# Run training
print("\n=== Running C-TWD-KGE training (15 epochs max) ===")
out, err = ssh_cmd(f'cd {PROJECT} && ulimit -n 65535 && timeout 480 {PYTHON} scripts/train_ctwd_fast.py 2>&1', timeout=500)
print(f"Output:\n{out[-4000:]}")
if err:
    print(f"STDERR:\n{err[-500:]}")