#!/usr/bin/env python3
"""Evaluate the best existing C-TWD-KGE checkpoint."""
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

# Evaluate the best checkpoint using the train_ctwd_fast.py script with eval_only mode
eval_script = '''cat > /root/autodl-tmp/graphrag2/ctwd_kge/scripts/eval_best.py << 'EVAL'
#!/root/autodl-tmp/conda_envs/test/bin/python
"""Evaluate the best C-TWD-KGE checkpoint."""
import sys, torch, json, time, logging
sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')
from models import C_TWD_KGE
from data.loaders import create_dataloaders
from evaluation.evaluate import evaluate_filtered

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
logger = logging.getLogger('eval')

device = torch.device('cuda')
logger.info("Loading data...")
_, _, test_loader = create_dataloaders(
    '/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
test_dataset = test_loader.dataset

# Load best checkpoint
ckpt = torch.load('/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_kge_20260509_125623.pt', map_location=device)
logger.info(f"Loaded checkpoint: val_loss={ckpt['val_loss']:.4f}, alpha={ckpt['alpha']:.4f}, beta={ckpt['beta']:.4f}")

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
model.load_state_dict(ckpt['model_state_dict'])
logger.info("Model loaded from checkpoint")

logger.info("Evaluating on 500 test triples...")
eval_triples = test_dataset.test_triples[:500]
t1 = time.time()
mrr, h1, h3, h10 = evaluate_filtered(model, eval_triples,
                                       test_dataset.all_triples_set, test_dataset.num_entities)
logger.info(f"Eval time: {time.time()-t1:.0f}s")
logger.info(f"Results - MRR: {mrr:.4f}, Hits@1: {h1:.4f}, Hits@3: {h3:.4f}, Hits@10: {h10:.4f}")

results = {
    'model': 'C-TWD-KGE-best-ckpt', 'MRR': mrr, 'Hits@1': h1, 'Hits@3': h3, 'Hits@10': h10,
    'val_loss': ckpt['val_loss'], 'alpha': ckpt['alpha'], 'beta': ckpt['beta']
}
with open('/root/autodl-tmp/graphrag2/ctwd_kge/logs/ctwd_kge_best_eval.json', 'w') as f:
    json.dump(results, f, indent=2)
logger.info(f"Results: {results}")
EVAL
echo "Eval script written"'''

out, err = ssh_cmd(eval_script, timeout=15)
print(out.strip())

print("\n=== Evaluating best checkpoint ===")
out, err = ssh_cmd(f'cd {PROJECT} && {PYTHON} scripts/eval_best.py 2>&1', timeout=120)
print(f"Output:\n{out[-2000:]}")
if err:
    print(f"STDERR:\n{err[-300:]}")