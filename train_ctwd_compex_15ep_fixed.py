#!/usr/bin/env python3
"""Train C-TWD-CompEx - 15 epochs version with FIXED TWD initialization.

BUG FOUND: beta_logit_init=0.0 causes beta=sigmoid(0.0)=0.5, and with alpha=sigmoid(0.0)=0.5,
boundary region [0.5, 0.5] is EMPTY → twd_loss always 0 → TWD params never learn.

FIX: beta_logit_init=-2.0 → beta=sigmoid(-2.0)≈0.1, alpha=sigmoid(0.0)=0.5 → [0.1, 0.5] valid.

Also runs for 15 epochs to be FAIR vs C-TWD-KGE 15 epochs.
"""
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

# Write the fixed training script
create_train = '''cat > /root/autodl-tmp/graphrag2/ctwd_kge/scripts/train_ctwd_compex_15ep_fixed.py << 'TRAIN'
#!/root/autodl-tmp/conda_envs/test/bin/python
"""C-TWD-CompEx: 15 epochs with FIXED TWD initialization.

BUG FIX: beta_logit_init=-2.0 (was 0.0)
- beta_logit_init=0.0 gave beta=sigmoid(0.0)=0.5
- With alpha=sigmoid(0.0)=0.5, boundary [0.5,0.5] empty → twd_loss=0
- Now: beta_logit_init=-2.0 → beta≈0.1, alpha≈0.5, boundary [0.1,0.5] valid
"""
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
log_file = f'{log_dir}/ctwd_compex_fixed_{ts}.log'

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(message)s',
    handlers=[logging.FileHandler(log_file), logging.StreamHandler()]
)
logger = logging.getLogger('ctwd_compex_fixed')

device = torch.device('cuda')
logger.info("="*60)
logger.info("C-TWD-CompEx Training - 15 epochs (FIXED TWD init)")
logger.info(f"Bug fix: beta_logit_init=-2.0 (was 0.0)")
logger.info(f"Log: {log_file}")
logger.info(f"Device: {device}")

train_loader, val_loader, test_loader = create_dataloaders(
    '/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
test_dataset = test_loader.dataset
logger.info(f"Entities: {test_dataset.num_entities}, Relations: {test_dataset.num_relations}")
logger.info(f"Train: {len(train_loader.dataset)}, Test: {len(test_dataset.test_triples)}")

# SAME communities as C-TWD-KGE
entity_rels = defaultdict(set)
for h, r, t in train_loader.dataset.triples:
    entity_rels[h].add(('out', r))
    entity_rels[t].add(('in', r))

entity_keys = {e: tuple(sorted(entity_rels.get(e, set()))) for e in range(test_dataset.num_entities)}
community_members = defaultdict(list)
for e, key in entity_keys.items():
    community_members[hash(key) % 500].append(e)
community_members = {k: v for k, v in community_members.items() if len(v) >= 5}
logger.info(f"Communities: {len(community_members)}, avg size: {sum(len(v) for v in community_members.values())/len(community_members):.1f}")

# Create model with FIXED TWD init
model = C_TWD_CompEx(
    num_entities=test_dataset.num_entities,
    num_relations=test_dataset.num_relations,
    embedding_dim=256,
    margin=1.0,
    lambda_community=0.1,
    gamma_intra=0.01,
    alpha_logit_init=0.0,     # alpha=sigmoid(0)=0.5
    beta_logit_init=-2.0       # BUG FIX: beta=sigmoid(-2)≈0.1 (was 0.0)
).to(device)

logger.info(f"Params: {sum(p.numel() for p in model.parameters())}")
logger.info(f"Initial alpha: {torch.sigmoid(model.alpha).item():.4f} (logit={model.alpha.item():.4f})")
logger.info(f"Initial beta: {torch.sigmoid(model.beta).item():.4f} (logit={model.beta.item():.4f})")
logger.info(f"Expected boundary region: [{torch.sigmoid(model.beta).item():.2f}, {torch.sigmoid(model.alpha).item():.2f}]")

# Config - 15 epochs to match C-TWD-KGE
config = {
    'learning_rate': 0.001,
    'num_epochs': 15,
    'eval_freq': 5,
    'grad_clip': 1.0,
    'weight_decay': 0.0,
    'lr_patience': 8,
    'early_stop_patience': 10,
    'use_amp': False
}
logger.info(f"Config: {config}")

t0 = time.time()
model, best_val = train_loop(
    model, train_loader, val_loader, config, device,
    logger=logger,
    community_members=community_members,
    lambda_community=0.1
)
train_time = time.time() - t0

final_alpha = torch.sigmoid(model.alpha).item()
final_beta = torch.sigmoid(model.beta).item()
logger.info(f"Training done in {train_time:.0f}s. Best val: {best_val:.4f}")
logger.info(f"Final alpha: {final_alpha:.4f} (logit={model.alpha.item():.4f})")
logger.info(f"Final beta: {final_beta:.4f} (logit={model.beta.item():.4f})")
logger.info(f"TWD params changed: alpha delta={abs(model.alpha.item()):.4f}, beta delta={abs(model.beta.item() + 2.0):.4f}")

os.makedirs('/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints', exist_ok=True)
torch.save({
    'model_state_dict': model.state_dict(),
    'val_loss': best_val,
    'alpha_logit': model.alpha.item(),
    'beta_logit': model.beta.item(),
    'alpha': final_alpha,
    'beta': final_beta
}, f'/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_compex_fixed_{ts}.pt')

logger.info("Evaluating on 500 test triples...")
eval_triples = test_dataset.test_triples[:500]
t1 = time.time()
mrr, h1, h3, h10 = evaluate_filtered(model, eval_triples,
                                       test_dataset.all_triples_set, test_dataset.num_entities)
logger.info(f"Eval time: {time.time()-t1:.0f}s")
logger.info(f"Results - MRR: {mrr:.4f}, Hits@1: {h1:.4f}, Hits@3: {h3:.4f}, Hits@10: {h10:.4f}")

results = {
    'model': 'C-TWD-CompEx-fixed', 'MRR': mrr, 'Hits@1': h1, 'Hits@3': h3, 'Hits@10': h10,
    'val_loss': best_val, 'alpha': final_alpha, 'beta': final_beta,
    'alpha_logit': model.alpha.item(), 'beta_logit': model.beta.item(),
    'train_time': train_time, 'epochs': 15, 'log_file': log_file
}
with open(f'{log_dir}/ctwd_compex_fixed_results.json', 'w') as f:
    json.dump(results, f, indent=2)

logger.info("\\n" + "="*60)
logger.info("COMPARISON TABLE (WN18RR, 500 test triples)")
logger.info("="*60)
logger.info(f"{'Model':<22} {'MRR':>10} {'Hits@1':>10} {'Hits@3':>10} {'Hits@10':>10}")
logger.info("-"*60)
comparisons = [
    ('TransE', 0.160, 0.044, 0.210, 0.394),
    ('RotatE', 0.184, 0.100, 0.212, 0.332),
    ('CompEx (baseline)', 0.418, 0.384, 0.440, 0.482),
    ('R-GCN', 0.184, 0.052, 0.260, 0.462),
    ('C-TWD-KGE (15ep)', 0.187, 0.034, 0.294, 0.458),
    ('C-TWD-CompEx (8ep)', 0.132, 0.114, 0.142, 0.152),
    ('C-TWD-CompEx (15ep FIX)', mrr, h1, h3, h10),
]
for name, *vals in comparisons:
    marker = " <-- NEW" if name == 'C-TWD-CompEx (15ep FIX)' else ""
    logger.info(f"{name:<22} {vals[0]:>10.4f} {vals[1]:>10.4f} {vals[2]:>10.4f} {vals[3]:>10.4f}{marker}")
logger.info("="*60)
logger.info(f"Log: {log_file}")
TRAIN
echo "Fixed script written"'''

out, err = ssh_cmd(create_train, timeout=15)
print(out.strip())

# Run training - 15 epochs
print("\n=== Running C-TWD-CompEx 15 epochs (FIXED TWD init) ===")
out, err = ssh_cmd(f'cd {PROJECT} && ulimit -n 65535 && timeout 1200 {PYTHON} scripts/train_ctwd_compex_15ep_fixed.py 2>&1', timeout=1250)
print(f"Output:\n{out[-6000:]}")
if err:
    print(f"STDERR:\n{err[-500:]}")
