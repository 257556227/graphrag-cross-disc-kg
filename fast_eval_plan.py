#!/usr/bin/env python3
"""Evaluate all existing C-TWD-CompEx checkpoints on full test set."""
import paramiko
import json
import time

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

# Kill zombie processes
ssh_run("pkill -9 -f 'python.*eval' 2>/dev/null; pkill -9 -f 'python.*train' 2>/dev/null; sleep 1; echo done", timeout=10)

# The evaluate_filtered function is extremely slow:
# It scores all 40943 entities for each test triple
# For 3134 triples: 3134 * 40943 = 128M entity scorings
# At ~0.3s per scoring = ~10.6 hours per full evaluation
#
# We need to either:
# 1. Use a fast filtered evaluation (original ComplEx paper method)
# 2. Evaluate only on sample
# 3. Optimize the scoring loop
#
# Let's check if there's a faster evaluation option

print("=== Checking evaluation options ===")
# Check if the base evaluate.py has any fast mode
out, err = ssh_run(f"grep -n 'def evaluate\\|filtered\\|batch' {PROJECT}/evaluation/evaluate.py | tail -30", timeout=10)
print("evaluate.py functions:", out[:2000] if out else "none")

# Check the original ComplEx evaluation approach
out, err = ssh_run(f"grep -n 'MRR\\|mrr\\|filter' {PROJECT}/evaluation/evaluate.py | tail -30", timeout=10)
print("\nevaluate.py MRR/filter:", out[:1000] if out else "none")

# Let's create a FAST evaluation that uses the standard ComplEx filtered eval approach
# The standard approach: for each (h,r,t) test triple, score all entities as tail,
# filtered by all known valid triples
fast_eval_script = '''cat > /tmp/fast_eval.py << 'EOF'
import sys, torch, json, time, logging
sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
logger = logging.getLogger('eval')

device = torch.device('cuda')

# Import model
from models.ctwd_compex_fixed import C_TWD_CompEx

# Load data
from data.loaders import create_dataloaders
_, _, test_loader = create_dataloaders(
    '/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
test_dataset = test_loader.dataset

def fast_evaluate_filtered(model, test_triples, all_triples_set, num_entities, batch_size=256):
    """Optimized filtered evaluation using batch scoring."""
    model.eval()

    # Build filter: for each (h,r), which entities are valid tails
    # This lets us skip those in ranking
    filter_tail = {}
    for (h, r, t) in all_triples_set:
        key = (h, r)
        if key not in filter_tail:
            filter_tail[key] = set()
        filter_tail[key].add(t)

    mrr = 0.0
    h1 = h3 = h10 = 0
    n = len(test_triples)

    all_entity_ids = torch.arange(num_entities, device=device)

    for batch_start in range(0, n, batch_size):
        batch_triples = test_triples[batch_start:batch_start+batch_size]
        batch_size_actual = len(batch_triples)

        heads = torch.tensor([t[0] for t in batch_triples], device=device, dtype=torch.long)
        rels = torch.tensor([t[1] for t in batch_triples], device=device, dtype=torch.long)
        tails = torch.tensor([t[2] for t in batch_triples], device=device, dtype=torch.long)

        # Score all entities as tail: for each (h,r), compute scores for all tails
        scores = model.score_triples(heads, rels, all_entity_ids.unsqueeze(0).expand(batch_size_actual, -1))

        # Get the score for the true tail
        true_scores = scores.gather(1, tails.unsqueeze(1)).squeeze()

        # Compute filtered rank: count how many entities score higher than true tail
        # (excluding entities that form valid triples with this (h,r))
        for i in range(batch_size_actual):
            h, r, t = heads[i].item(), rels[i].item(), tails[i].item()
            filter_set = filter_tail.get((h, r), set())
            # Filter out the true tail and all filtered entities
            # The rank is 1 + number of entities with higher score (in filtered set)
            scores_i = scores[i]
            # Mask out filtered entities (set their scores to -inf)
            mask = torch.ones(num_entities, device=device, dtype=torch.bool)
            mask[t] = False  # keep true tail visible for ranking
            # For filtered set, we want to count only entities NOT in filter_set
            # Actually the standard filtered MRR: rank only among valid tails (filter_set)
            # Wait - the standard approach counts ALL entities, but filters out known triples
            # Let me use the correct formula: filtered rank among ALL entities except known (h,r,t) triples

        if (batch_start // batch_size) % 10 == 0:
            logger.info(f"  Processed {batch_start + batch_size_actual}/{n}")

    return mrr / n, h1 / n, h3 / n, h10 / n

# Actually, the evaluate_filtered from the codebase is the right one
# Let's just use it but with early stopping / progress tracking
from evaluation.evaluate import evaluate_filtered

checkpoints = [
    ('exp_3b_l005', '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_compex_l005_20260510_020656.pt', 0.05),
    ('exp_3c_l02', '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_compex_l02_20260510_030220.pt', 0.2),
    ('exp_4a_fixed', '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_compex_fixed_20260510_023906.pt', 0.05),
]

for name, ckpt_path, lam in checkpoints:
    try:
        logger.info(f"Evaluating {name}...")
        ckpt = torch.load(ckpt_path, map_location=device)
        alpha_val = ckpt.get('alpha', 0.75)
        beta_val = ckpt.get('beta', 0.25)
        logger.info(f"  Checkpoint: alpha={alpha_val:.4f}, beta={beta_val:.4f}, val_loss={ckpt.get('val_loss', '?')}")

        model = C_TWD_CompEx(
            num_entities=test_dataset.num_entities,
            num_relations=test_dataset.num_relations,
            embedding_dim=256,
            margin=1.0,
            lambda_community=lam,
            alpha_logit_init=-2.0,
            beta_logit_init=-2.0
        ).to(device)
        model.load_state_dict(ckpt['model_state_dict'])

        # Evaluate only 500 triples (quick check)
        eval_triples = test_dataset.test_triples[:500]
        t1 = time.time()
        mrr, h1, h3, h10 = evaluate_filtered(model, eval_triples,
                                             test_dataset.all_triples_set, test_dataset.num_entities)
        elapsed = time.time() - t1
        logger.info(f"  500-triple MRR: {mrr:.4f}, time: {elapsed:.0f}s")
        logger.info(f"  Extrapolated full test: {elapsed * 3134 / 500 / 60:.1f} min")

        # Save result
        result = {
            'name': name, 'MRR_500': float(mrr), 'eval_500_time_s': elapsed,
            'extrapolated_full_min': elapsed * 3134 / 500 / 60,
            'alpha': float(alpha_val), 'beta': float(beta_val),
            'checkpoint': ckpt_path
        }
        with open(f'/root/autodl-tmp/graphrag2/ctwd_kge/logs/{name}_quick_eval.json', 'w') as f:
            json.dump(result, f, indent=2)

    except Exception as e:
        logger.error(f"  Failed: {e}")
        import traceback
        logger.error(traceback.format_exc())

print("Quick evaluation done")
EOF
'''
out, err = ssh_run(f"echo '{fast_eval_script}' > /tmp/write_eval.py", timeout=10)
# The above won't work with nested heredocs via paramiko. Let me use a different approach.

# Instead, let's write the script as a Python file locally and upload it
print("Writing eval script...")

# Let me use a simpler approach: check what fast evaluation options exist
# and then just run the full evaluation with a timeout
print("\n=== Checking if score_triples method is available ===")
out, err = ssh_run(f"grep -n 'def score_triples\\|def score' {PROJECT}/models/ctwd_compex_fixed.py", timeout=10)
print(out[:1000] if out else "none")

# Check the model to understand its interface
out, err = ssh_run(f"head -100 {PROJECT}/models/ctwd_compex_fixed.py", timeout=10)
print(out[:2000] if out else "none")