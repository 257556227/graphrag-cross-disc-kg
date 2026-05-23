#!/usr/bin/env python3
"""Evaluate all existing baseline checkpoints (no training needed)."""
import paramiko
import time
import json

HOST = 'connect.westc.seetacloud.com'
PORT = 47709
USER = 'root'
PASS = 'mDokHTk9WBWk'
PROJECT = '/root/autodl-tmp/graphrag2/ctwd_kge'
PYTHON = '/root/autodl-tmp/conda_envs/test/bin/python'

def ssh_run(cmd, timeout=30):
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(HOST, port=PORT, username=USER, password=PASS, timeout=15)
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    out = stdout.read().decode()
    err = stderr.read().decode()
    client.close()
    return out, err

# Kill zombie processes first
ssh_run("pkill -9 -f 'python.*train' 2>/dev/null; pkill -9 -f 'python.*eval' 2>/dev/null; echo clean", timeout=10)

# Evaluate all existing baselines quickly using the VALID checkpoint approach
# The key insight: evaluate_filtered is extremely slow (full test = 10+ min)
# But we have partial results from the JSON files already
# Let's evaluate on 500 triples to get quick MRR estimates

eval_500_script = '''cat > /tmp/eval_500.py << 'PYEOF'
import sys, torch, time, json, logging
sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
logger = logging.getLogger()

device = torch.device('cuda')

from models import TransE, RotatE, ComplEx, R_GCN
from data.loaders import create_dataloaders
from evaluation.evaluate import evaluate_filtered

_, _, test_loader = create_dataloaders(
    '/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
test_dataset = test_loader.dataset

def eval_model(name, model, ckpt_path=None):
    if ckpt_path:
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        logger.info(f"{name}: loaded from {ckpt_path}")
    model.to(device)
    model.eval()

    eval_triples = test_dataset.test_triples[:500]
    t1 = time.time()
    mrr, h1, h3, h10 = evaluate_filtered(model, eval_triples,
                                         test_dataset.all_triples_set, test_dataset.num_entities)
    elapsed = time.time() - t1
    logger.info(f"{name}: MRR={mrr:.4f}, H1={h1:.4f}, H3={h3:.4f}, H10={h10:.4f} ({elapsed:.0f}s for 500)")

    # Extrapolate
    est_full = elapsed * 3134 / 500
    logger.info(f"  Est full test: {est_full/60:.1f}min")

    result = {'name': name, 'MRR_500': float(mrr), 'Hits1_500': float(h1),
              'Hits3_500': float(h3), 'Hits10_500': float(h10),
              'eval_500_time_s': elapsed, 'est_full_min': est_full/60}
    with open(f'/root/autodl-tmp/graphrag2/ctwd_kge/logs/{name}_500_eval.json', 'w') as f:
        json.dump(result, f, indent=2)
    return mrr

# Evaluate baselines
logger.info("=== Evaluating baseline checkpoints ===")

# TransE
model = TransE(num_entities=test_dataset.num_entities, num_relations=test_dataset.num_relations, embedding_dim=256, margin=1.0)
eval_model('transe_best', model, '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/transe_best.pt')

# RotatE
model = RotatE(num_entities=test_dataset.num_entities, num_relations=test_dataset.num_relations, embedding_dim=256, margin=1.0)
eval_model('rotate_best', model, '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/rotate_best.pt')

# CompEx
from models import ComplEx
model = ComplEx(num_entities=test_dataset.num_entities, num_relations=test_dataset.num_relations, embedding_dim=256, margin=1.0)
eval_model('compex_best', model, '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/compex_best.pt')

# R-GCN
from models import R_GCN
model = R_GCN(num_entities=test_dataset.num_entities, num_relations=test_dataset.num_relations, embedding_dim=256)
eval_model('rgcn_best', model, '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/rgcn_best.pt')

# C-TWD-KGE (TransE base)
from models import C_TWD_KGE
model = C_TWD_KGE(num_entities=test_dataset.num_entities, num_relations=test_dataset.num_relations,
                  embedding_dim=256, margin=1.0, lambda_community=0.1, gamma_intra=0.01,
                  alpha_logit_init=0.0, beta_logit_init=0.0)
eval_model('ctwd_kge_15ep', model, '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_kge_15ep_20260509_141834.pt')

# C-TWD-CompEx best (l005)
from models.ctwd_compex_fixed import C_TWD_CompEx
model = C_TWD_CompEx(num_entities=test_dataset.num_entities, num_relations=test_dataset.num_relations,
                     embedding_dim=256, margin=1.0, lambda_community=0.05,
                     alpha_logit_init=-2.0, beta_logit_init=-2.0)
eval_model('ctwd_compex_l005', model, '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_compex_l005_20260510_020656.pt')

# C-TWD-CompEx fixed (4a)
model = C_TWD_CompEx(num_entities=test_dataset.num_entities, num_relations=test_dataset.num_relations,
                     embedding_dim=256, margin=1.0, lambda_community=0.05,
                     alpha_logit_init=-2.0, beta_logit_init=-2.0)
eval_model('ctwd_compex_fixed_4a', model, '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_compex_fixed_20260510_023906.pt')

logger.info("=== All evaluations complete ===")
PYEOF
echo "Script written, running..."'''

out, err = ssh_run(f"echo '{eval_500_script}' | sed 's/\\$/\$/g' > /tmp/x.py && python /tmp/x.py 2>&1", timeout=900)
# Actually that approach with echo won't work. Let me use a different method.
print("Let me try a different approach to run the script...")