#!/usr/bin/env python3
"""Re-run TransH final evaluation (fixes torch.load weights_only issue)."""
import paramiko
import os

SSH_HOST = "connect.westc.seetacloud.com"
SSH_PORT = 47709
SSH_USER = "root"
SSH_PASS = "mDokHTk9WBWk"
PYTHON_PATH = "/root/autodl-tmp/conda_envs/test/bin/python"
REMOTE_DIR = "/root/autodl-tmp/graphrag2/ctwd_kge"

# Fix torch.load in transh_model.py and re-run eval
EVAL_SCRIPT = """
import torch, json, os, sys
sys.path.insert(0, '.')
from transh_model import TransH, load_triples, build_mappings, triples_to_ids, evaluate_filtered

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
train = load_triples('data/WN18RR/train.txt')
valid = load_triples('data/WN18RR/valid.txt')
test = load_triples('data/WN18RR/test.txt')
entity2id, relation2id = build_mappings(train + valid + test)

train_ids = triples_to_ids(train, entity2id, relation2id)
valid_ids = triples_to_ids(valid, entity2id, relation2id)
test_ids = triples_to_ids(test, entity2id, relation2id)
all_set = set(train_ids + valid_ids + test_ids)

model = TransH(len(entity2id), len(relation2id), 256, 1.0).to(device)
ckpt = torch.load('checkpoint/transh/best_model.pt', weights_only=False)
model.load_state_dict(ckpt['model_state_dict'])
print('Loaded best model from epoch', ckpt['epoch']+1)

metrics = evaluate_filtered(model, test_ids, all_set, entity2id, device)
print('MRR:', metrics['MRR'])
print('Hits@1:', metrics['Hits@1'])
print('Hits@3:', metrics['Hits@3'])
print('Hits@10:', metrics['Hits@10'])

with open('checkpoint/transh/results.json', 'w') as f:
    json.dump({'model': 'TransH', 'final_metrics': metrics, 'best_epoch': ckpt['epoch']+1}, f, indent=2)
print('Results saved.')
"""

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(SSH_HOST, port=SSH_PORT, username=SSH_USER, password=SSH_PASS)

# Upload eval script
sftp = client.open_sftp()
with sftp.open(f'{REMOTE_DIR}/eval_transh_final.py', 'w') as f:
    f.write(EVAL_SCRIPT)
sftp.close()
print("Uploaded eval script")

# Run it
cmd = f"cd {REMOTE_DIR} && {PYTHON_PATH} -u eval_transh_final.py"
stdin, stdout, stderr = client.exec_command(cmd, timeout=180)
out = stdout.read().decode('utf-8')
err = stderr.read().decode('utf-8')
print(out)
if err:
    print("STDERR:", err[:500])

client.close()
