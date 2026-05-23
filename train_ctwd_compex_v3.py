#!/usr/bin/env python3
"""Train C-TWD-CompEx - 8 epochs version (~8*57=456s + eval fits in 500s)."""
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

print("Killing old processes...")
ssh_cmd("killall -9 python 2>/dev/null; sleep 1; echo done", timeout=10)

create_train = '''cat > /root/autodl-tmp/graphrag2/ctwd_kge/scripts/train_ctwd_compex_v3.py << 'TRAIN'
#!/root/autodl-tmp/conda_envs/test/bin/python
"""Train C-TWD-CompEx: 8 epochs (fits in ~500s)."""
import os, sys, torch, json, time, logging
from collections import defaultdict

sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')
from models.ctwd_compex import C_TWD_CompEx
from data.loaders import create_dataloaders
from training.train_loop import train_loop
from evaluation.evaluate import evaluate_filtered

ts = time.strftime('%Y%m%d_%H%M%S')
log_dir = '/root/autodl-tmp/graphrag2/ctwd_kge/logs'
os.makedirs(log_dir, exist_ok=True)
log_file = f'{log_dir}/ctwd_compex_{ts}.log'

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(message)s',
    handlers=[logging.FileHandler(log_file), logging.StreamHandler()]
)
logger = logging.getLogger('ctwd_compex')

device = torch.device('cuda')
logger.info("="*60)
logger.info("C-TWD-CompEx Training (8 epochs, eval at 4)")
logger.info(f"Log: {log_file}")
logger.info(f"Device: {device}")

train_loader, val_loader, test_loader = create_dataloaders(
    '/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
test_dataset = test_loader.dataset
logger.info(f"Entities: {test_dataset.num_entities}, Relations: {test_dataset.num_relations}")

entity_rels = defaultdict(set)
for h, r, t in train_loader.dataset.triples:
    entity_rels[h].add(('out', r))
    entity_rels[t].add(('in', r))

entity_keys = {e: tuple(sorted(entity_rels.get(e, set()))) for e in range(test_dataset.num_entities)}
community_members = defaultdict(list)
for e, key in entity_keys.items():
    community_members[hash(key) % 500].append(e)
community_members = {k: v for k, v in community_members.items() if len(v) >= 5}
logger.info(f"Communities: {len(community_members)}")

model = C_TWD_CompEx(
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

config = {
    'learning_rate': 0.001,
    'num_epochs': 8,
    'eval_freq': 4,
    'grad_clip': 1.0,
    'weight_decay': 0.0,
    'lr_patience': 4,
    'early_stop_patience': 4,
    'use_amp': False
}
t0 = time.time()
model, best_val = train_loop(
    model, train_loader, val_loader, config, device,
    logger=logger,
    community_members=community_members,
    lambda_community=0.1
)
train_time = time.time() - t0
logger.info(f"Training done in {train_time:.0f}s. Best val: {best_val:.4f}")
logger.info(f"Final alpha: {model.alpha.item():.4f}, beta: {model.beta.item():.4f}")

os.makedirs('/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints', exist_ok=True)
torch.save({
    'model_state_dict': model.state_dict(),
    'val_loss': best_val,
    'alpha': model.alpha.item(),
    'beta': model.beta.item()
}, f'/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_compex_{ts}.pt')

logger.info("Evaluating on 500 test triples...")
eval_triples = test_dataset.test_triples[:500]
t1 = time.time()
mrr, h1, h3, h10 = evaluate_filtered(model, eval_triples,
                                       test_dataset.all_triples_set, test_dataset.num_entities)
logger.info(f"Eval time: {time.time()-t1:.0f}s")
logger.info(f"Results - MRR: {mrr:.4f}, Hits@1: {h1:.4f}, Hits@3: {h3:.4f}, Hits@10: {h10:.4f}")

results = {
    'model': 'C-TWD-CompEx', 'MRR': mrr, 'Hits@1': h1, 'Hits@3': h3, 'Hits@10': h10,
    'val_loss': best_val, 'alpha': model.alpha.item(), 'beta': model.beta.item(),
    'train_time': train_time, 'log_file': log_file
}
with open(f'{log_dir}/ctwd_compex_results.json', 'w') as f:
    json.dump(results, f, indent=2)

baseline = {
    'TransE': 0.160, 'RotatE': 0.184, 'CompEx': 0.418,
    'R-GCN': 0.184, 'C-TWD-KGE': 0.187, 'C-TWD-CompEx': mrr
}
logger.info("\\n" + "="*50)
for name, v in baseline.items():
    marker = " <-- NEW" if name == 'C-TWD-CompEx' else ""
    logger.info(f"{name:<15} MRR: {v:.4f}{marker}")
logger.info("="*50)
logger.info(f"Log: {log_file}")
TRAIN
echo "v3 script written"'''

out, err = ssh_cmd(create_train, timeout=15)
print(out.strip())

print("\n=== Running C-TWD-CompEx v3 (8 epochs) ===")
out, err = ssh_cmd(f'cd {PROJECT} && ulimit -n 65535 && timeout 500 {PYTHON} scripts/train_ctwd_compex_v3.py 2>&1', timeout=520)
print(f"Output:\n{out[-4000:]}")
if err:
    print(f"STDERR:\n{err[-300:]}")