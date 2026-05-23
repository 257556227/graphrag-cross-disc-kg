#!/usr/bin/env python3
"""Evaluate all existing checkpoints on 500 test triples for quick MRR comparison."""
import paramiko
import time
import json
import base64
import sys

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

def upload_script(script_content, remote_path):
    """Upload script via base64 encoding."""
    encoded = base64.b64encode(script_content.encode()).decode()
    # Split into multiple commands to avoid command line length limits
    chunks = [encoded[i:i+5000] for i in range(0, len(encoded), 5000)]
    ssh_run(f"echo -n '{chunks[0]}' > {remote_path}", timeout=15)
    for chunk in chunks[1:]:
        ssh_run(f"echo -n '{chunk}' >> {remote_path}", timeout=15)
    # Decode
    out, err = ssh_run(f"base64 -d {remote_path} > {remote_path}.tmp && mv {remote_path}.tmp {remote_path}", timeout=15)
    return out, err

# Kill zombie processes
ssh_run("pkill -9 -f 'python.*train' 2>/dev/null; pkill -9 -f 'python.*eval' 2>/dev/null; echo clean", timeout=10)

script_content = '''#!/usr/bin/env python3
"""Quick evaluation of all baseline checkpoints on 500 triples."""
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
eval_triples = test_dataset.test_triples[:500]
all_triples = test_dataset.all_triples_set
num_entities = test_dataset.num_entities

def eval_checkpoint(name, ModelClass, ckpt_path, **model_kwargs):
    try:
        logger.info(f"Evaluating {name}...")
        model = ModelClass(**model_kwargs).to(device)
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        model.eval()
        t1 = time.time()
        mrr, h1, h3, h10 = evaluate_filtered(model, eval_triples, all_triples, num_entities)
        elapsed = time.time() - t1
        est_full = elapsed * 3134 / 500
        logger.info(f"  {name}: MRR={mrr:.4f} ({elapsed:.0f}s, est full: {est_full/60:.1f}min)")
        result = {'name': name, 'MRR': float(mrr), 'Hits1': float(h1), 'Hits3': float(h3), 'Hits10': float(h10),
                  'time_500': elapsed, 'est_full_min': est_full/60, 'checkpoint': ckpt_path}
        with open(f'/root/autodl-tmp/graphrag2/ctwd_kge/logs/{name}_500eval.json', 'w') as f:
            json.dump(result, f, indent=2)
        return mrr
    except Exception as e:
        logger.error(f"  {name} failed: {e}")
        return None

# Baseline models
eval_checkpoint('TransE', TransE, '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/transe_best.pt',
                num_entities=num_entities, num_relations=test_dataset.num_relations,
                embedding_dim=256, margin=1.0)

eval_checkpoint('RotatE', RotatE, '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/rotate_best.pt',
                num_entities=num_entities, num_relations=test_dataset.num_relations,
                embedding_dim=256, margin=1.0)

eval_checkpoint('ComplEx', ComplEx, '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/compex_best.pt',
                num_entities=num_entities, num_relations=test_dataset.num_relations,
                embedding_dim=256, margin=1.0)

eval_checkpoint('R-GCN', R_GCN, '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/rgcn_best.pt',
                num_entities=num_entities, num_relations=test_dataset.num_relations,
                embedding_dim=256)

# C-TWD-KGE (TransE base)
from models import C_TWD_KGE
eval_checkpoint('C-TWD-KGE', C_TWD_KGE, '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_kge_15ep_20260509_141834.pt',
                num_entities=num_entities, num_relations=test_dataset.num_relations,
                embedding_dim=256, margin=1.0, lambda_community=0.1, gamma_intra=0.01,
                alpha_logit_init=0.0, beta_logit_init=0.0)

# C-TWD-CompEx (best: l005 with lambda=0.05)
from models.ctwd_compex_fixed import C_TWD_CompEx
eval_checkpoint('C-TWD-CompEx-l005', C_TWD_CompEx, '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_compex_l005_20260510_020656.pt',
                num_entities=num_entities, num_relations=test_dataset.num_relations,
                embedding_dim=256, margin=1.0, lambda_community=0.05,
                alpha_logit_init=-2.0, beta_logit_init=-2.0)

eval_checkpoint('C-TWD-CompEx-fixed-4a', C_TWD_CompEx, '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_compex_fixed_20260510_023906.pt',
                num_entities=num_entities, num_relations=test_dataset.num_relations,
                embedding_dim=256, margin=1.0, lambda_community=0.05,
                alpha_logit_init=-2.0, beta_logit_init=-2.0)

eval_checkpoint('C-TWD-CompEx-l02', C_TWD_CompEx, '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_compex_l02_20260510_030220.pt',
                num_entities=num_entities, num_relations=test_dataset.num_relations,
                embedding_dim=256, margin=1.0, lambda_community=0.2,
                alpha_logit_init=-2.0, beta_logit_init=-2.0)

logger.info("All evaluations complete")
'''

# Upload and run the script
print("=== Uploading evaluation script ===")
encoded = base64.b64encode(script_content.encode()).decode()
# Split into manageable chunks
chunk_size = 4000
chunks = [encoded[i:i+chunk_size] for i in range(0, len(encoded), chunk_size)]
print(f"Script size: {len(script_content)} chars, encoded: {len(encoded)} chars, {len(chunks)} chunks")

# Write chunks to remote file
cmd = f"python3 -c \"import base64; data=''"
for i, chunk in enumerate(chunks):
    cmd += f"+'{chunk}'"
cmd += f"; open('/tmp/eval_quick.py','w').write(base64.b64decode(data))\""
out, err = ssh_run(cmd, timeout=30)
print(f"Upload: {out.strip()}, {err[:200] if err else ''}")

# Run the script
print("\n=== Running evaluation (est 5-10 min for 7 models x 500 triples each) ===")
out, err = ssh_run(f"{PYTHON} /tmp/eval_quick.py 2>&1", timeout=900)
print(out[-5000:] if out else "NO OUTPUT")
if err:
    print(f"STDERR: {err[-1000:]}")

# Read results
print("\n=== Reading results ===")
out, err = ssh_run("cat /root/autodl-tmp/graphrag2/ctwd_kge/logs/*_500eval.json 2>/dev/null", timeout=10)
print(out[:5000] if out else "no result files")