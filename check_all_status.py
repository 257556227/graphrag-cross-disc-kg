#!/usr/bin/env python3
"""Check status of all experiments and evaluate remaining checkpoints."""
import paramiko
import json
import time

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
    time.sleep(1)
    out = stdout.read().decode()
    err = stderr.read().decode()
    client.close()
    return out, err

print("=== Checking running processes ===")
out, err = ssh_cmd("ps aux | grep python | grep -v grep | awk '{print $2, $11}' | tr '\n' '\n'", timeout=10)
print(out[:1000] if out else "none")

print("\n=== Checking GPU ===")
out, err = ssh_cmd("nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null || echo 'no nvidia'", timeout=10)
print(out[:500] if out else "none")

print("\n=== Checking checkpoints ===")
out, err = ssh_cmd(f"ls -lt {PROJECT}/checkpoints/ | grep ctwd", timeout=10)
print(out[:2000] if out else "none")

print("\n=== Checking logs ===")
out, err = ssh_cmd(f"ls -lt {PROJECT}/logs/ | grep exp", timeout=10)
print(out[:2000] if out else "none")

print("\n=== Checking SimKGC ===")
out, err = ssh_cmd("ls /root/autodl-tmp/graphrag2/simkgc 2>/dev/null || echo 'SimKGC not found'", timeout=10)
print(out[:500] if out else "none")
out, err = ssh_cmd("pip list 2>/dev/null | grep -i simkgc || echo 'SimKGC not installed'", timeout=10)
print(out[:500] if out else "none")

print("\n=== Checking if evaluate_filtered is slow ===")
# Test evaluate_filtered speed on a small batch
test_script = '''cat > /tmp/test_eval_speed.py << 'EOF'
import sys, torch, time
sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')
from models import C_TWD_CompEx
from data.loaders import create_dataloaders
from evaluation.evaluate import evaluate_filtered

device = torch.device('cuda')
_, _, test_loader = create_dataloaders(
    '/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
test_dataset = test_loader.dataset

# Load a checkpoint
ckpt_path = '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_compex_l005_20260510_020656.pt'
ckpt = torch.load(ckpt_path, map_location=device)

model = C_TWD_CompEx(
    num_entities=test_dataset.num_entities,
    num_relations=test_dataset.num_relations,
    embedding_dim=256,
    margin=1.0,
    lambda_community=0.05,
    alpha_logit_init=-2.0,
    beta_logit_init=-2.0
).to(device)
model.load_state_dict(ckpt['model_state_dict'])
print(f"Model loaded, alpha={ckpt['alpha']:.4f}, beta={ckpt['beta']:.4f}")

# Time evaluation on 50 triples
eval_triples = test_dataset.test_triples[:50]
t1 = time.time()
mrr, h1, h3, h10 = evaluate_filtered(model, eval_triples,
                                     test_dataset.all_triples_set, test_dataset.num_entities)
t2 = time.time()
print(f"50 triples eval time: {t2-t1:.1f}s, MRR={mrr:.4f}")
print(f"Estimated full test (3134 triples): {(t2-t1)*3134/50:.0f}s = {(t2-t1)*3134/50/60:.1f}min")
EOF
'''
out, err = ssh_cmd(test_script, timeout=15)
print(out[:500] if out else "none")
print(err[:500] if err else "none")

# Run the test
out, err = ssh_cmd(f"{PYTHON} /tmp/test_eval_speed.py 2>&1", timeout=300)
print("\n=== Eval speed test ===")
print(out[:3000] if out else "none")
print(err[:1000] if err else "none")