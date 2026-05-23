#!/usr/bin/env python3
"""Upload and run C-TWD-CompEx with margin+TWD ONLY on remote GPU server.

Direction B: CompEx + margin+TWD Loss (Core KPI)
Save embeddings periodically, evaluate at end.
"""
import paramiko, time, sys

HOST = 'connect.westc.seetacloud.com'
PORT = 47709
USER = 'root'
PASS = 'mDokHTk9WBWk'
PROJECT = '/root/autodl-tmp/graphrag2/ctwd_kge'
PYTHON = '/root/autodl-tmp/conda_envs/test/bin/python'

def ssh_cmd(client, cmd, timeout=30):
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    time.sleep(2)
    out = stdout.read().decode()
    err = stderr.read().decode()
    return out, err

def main():
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(HOST, port=PORT, username=USER, password=PASS, timeout=15)

    print("Killing old processes...")
    ssh_cmd(client, "killall -9 python 2>/dev/null; sleep 1; echo done", timeout=10)

    ts = time.strftime('%Y%m%d_%H%M%S')
    log_dir = '/root/autodl-tmp/graphrag2/ctwd_kge/logs'

    # Step 1: Create model file
    print("\n=== Creating model file ===")
    model_code = '''cat > /root/autodl-tmp/graphrag2/ctwd_kge/models/ctwd_compex_margin_twd.py << 'EOF'
#!/root/autodl-tmp/conda_envs/test/bin/python
"""C-TWD-CompEx with margin + TWD loss ONLY (no community losses)."""
import torch
import torch.nn as nn
import numpy as np

class C_TWD_CompEx_MarginTWD(nn.Module):
    def __init__(self, num_entities, num_relations, embedding_dim=256,
                 margin=1.0, alpha_logit_init=0.0, beta_logit_init=-2.0):
        super().__init__()
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.embedding_dim = embedding_dim
        self.margin = margin
        d = embedding_dim
        self.entity_embedding = nn.Embedding(num_entities, d * 2)
        self.relation_embedding = nn.Embedding(num_relations, d * 2)
        nn.init.xavier_uniform_(self.entity_embedding.weight)
        nn.init.xavier_uniform_(self.relation_embedding.weight)
        self.alpha = nn.Parameter(torch.tensor(alpha_logit_init))
        self.beta = nn.Parameter(torch.tensor(beta_logit_init))
        self.twd_weight = nn.Parameter(torch.tensor(1.0))

    def score(self, h, r, t):
        h_emb = self.entity_embedding(h)
        r_emb = self.relation_embedding(r)
        t_emb = self.entity_embedding(t)
        half = self.embedding_dim
        h_re, h_im = h_emb[:, :half], h_emb[:, half:]
        r_re, r_im = r_emb[:, :half], r_emb[:, half:]
        t_re, t_im = t_emb[:, :half], t_emb[:, half:]
        score_re = h_re * r_re - h_im * r_im - t_re
        score_im = h_re * r_im + h_im * r_re - t_im
        score = torch.sqrt(score_re ** 2 + score_im ** 2 + 1e-12)
        return -score.sum(dim=-1)

    def twd_loss(self, pos_score, neg_score):
        alpha_sigmoid = torch.sigmoid(self.alpha)
        beta_sigmoid = torch.sigmoid(self.beta)
        pos_conf = torch.sigmoid(pos_score)
        neg_conf = torch.sigmoid(neg_score)
        pos_boundary = ((pos_conf > beta_sigmoid) & (pos_conf <= alpha_sigmoid)).float()
        neg_boundary = ((neg_conf > beta_sigmoid) & (neg_conf <= alpha_sigmoid)).float()
        twd = (pos_boundary * (1 - pos_conf) + neg_boundary * neg_conf).mean()
        return twd * self.twd_weight

    def forward(self, pos_triples, neg_triples):
        h = pos_triples[:, 0]; r = pos_triples[:, 1]; t = pos_triples[:, 2]
        pos_score = self.score(h, r, t)
        h_neg = neg_triples[:, 0]; r_neg = neg_triples[:, 1]; t_neg = neg_triples[:, 2]
        neg_score = self.score(h_neg, r_neg, t_neg)
        base_loss = torch.clamp(self.margin + neg_score - pos_score, min=0).mean()
        twd = self.twd_loss(pos_score, neg_score)
        alpha_reg = (torch.sigmoid(self.alpha) - 0.75).pow(2).mean()
        beta_reg = (torch.sigmoid(self.beta) - 0.25).pow(2).mean()
        param_reg = alpha_reg + beta_reg
        total_loss = base_loss + twd + 0.01 * param_reg
        return total_loss

    def save_embeddings(self, path):
        """Save embeddings as numpy arrays (much smaller than full state dict)."""
        entity_emb = self.entity_embedding.weight.detach().cpu().numpy()
        relation_emb = self.relation_embedding.weight.detach().cpu().numpy()
        alpha_val = self.alpha.item()
        beta_val = self.beta.item()
        np.savez(path, entity_emb=entity_emb, relation_emb=relation_emb,
                 alpha=alpha_val, beta=beta_val)

def get_batch_tensor(batch):
    if torch.is_tensor(batch):
        return batch
    elif isinstance(batch, (list, tuple)):
        return batch[0]
    elif isinstance(batch, dict):
        for key in ['triples', 'data', 'x', 0]:
            if key in batch:
                val = batch[key]
                if torch.is_tensor(val):
                    return val
        for v in batch.values():
            if torch.is_tensor(v):
                return v
    raise ValueError(f"Cannot extract tensor from batch type {type(batch)}")
EOF'''
    ssh_cmd(client, model_code, timeout=30)
    print("Model file created")

    # Step 2: Create training script
    print("\n=== Creating training script ===")
    train_code = f'''cat > /root/autodl-tmp/graphrag2/ctwd_kge/scripts/train_ctwd_compex_margin_twd.py << 'EOF'
#!/root/autodl-tmp/conda_envs/test/bin/python
"""Train C-TWD-CompEx with margin+TWD ONLY (no community losses)."""
import os, sys, torch, json, time, logging, random, gc
sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')
from models.ctwd_compex_margin_twd import C_TWD_CompEx_MarginTWD, get_batch_tensor
from data.loaders import create_dataloaders

ts = "{ts}"
log_dir = '/root/autodl-tmp/graphrag2/ctwd_kge/logs'
os.makedirs(log_dir, exist_ok=True)
log_file = f'{{log_dir}}/ctwd_compex_margin_twd_{{ts}}.log'
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
    handlers=[logging.FileHandler(log_file), logging.StreamHandler()])
logger = logging.getLogger('ctwd_compex_margin_twd')

device = torch.device('cuda')
logger.info("="*60)
logger.info("Direction B: CompEx + margin+TWD Loss ONLY")
logger.info("Config: dim=256, epochs=10, lr=0.001, margin=1.0")

train_loader, val_loader, test_loader = create_dataloaders(
    '/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
test_dataset = test_loader.dataset
logger.info(f"Entities: {{test_dataset.num_entities}}, Relations: {{test_dataset.num_relations}}")
logger.info(f"Train: {{len(train_loader.dataset)}}, Test: {{len(test_dataset.test_triples)}}")

def generate_random_negative_samples(pos_triples, num_entities, all_pos_relations, device):
    batch_size = pos_triples.shape[0]
    neg_triples = []
    for i in range(batch_size):
        h, r, t = pos_triples[i].tolist()
        while True:
            new_t = random.randint(0, num_entities - 1)
            if new_t != t:
                if all_pos_relations is not None and (h, r) in all_pos_relations:
                    if new_t not in all_pos_relations[(h, r)]:
                        neg_triples.append([h, r, new_t])
                        break
                else:
                    neg_triples.append([h, r, new_t])
                    break
    return torch.tensor(neg_triples, dtype=torch.long, device=device)

all_pos_relations = {{}}
for h, r, t in train_loader.dataset.triples:
    if (h, r) not in all_pos_relations:
        all_pos_relations[(h, r)] = set()
    all_pos_relations[(h, r)].add(t)
for h, r, t in test_dataset.test_triples:
    if (h, r) not in all_pos_relations:
        all_pos_relations[(h, r)] = set()
    all_pos_relations[(h, r)].add(t)

model = C_TWD_CompEx_MarginTWD(
    num_entities=test_dataset.num_entities,
    num_relations=test_dataset.num_relations,
    embedding_dim=256, margin=1.0,
    alpha_logit_init=0.0, beta_logit_init=-2.0
).to(device)

logger.info(f"Params: {{sum(p.numel() for p in model.parameters())}}")
logger.info(f"Initial alpha: {{torch.sigmoid(model.alpha).item():.4f}}")
logger.info(f"Initial beta: {{torch.sigmoid(model.beta).item():.4f}}")

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
num_epochs = 10
eval_freq = 5
grad_clip = 1.0
best_val_loss = float('inf')

t0 = time.time()
for epoch in range(num_epochs):
    model.train()
    epoch_losses = []
    for batch_idx, batch in enumerate(train_loader):
        pos_triples = get_batch_tensor(batch).to(device)
        neg_triples = generate_random_negative_samples(
            pos_triples, test_dataset.num_entities, all_pos_relations, device)
        optimizer.zero_grad()
        loss = model(pos_triples, neg_triples)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        epoch_losses.append(loss.item())
        if batch_idx % 100 == 0:
            gc.collect()
            torch.cuda.empty_cache()

    avg_loss = sum(epoch_losses) / len(epoch_losses)
    logger.info(f"Epoch {{epoch}}: loss={{avg_loss:.4f}}")

    if (epoch + 1) % eval_freq == 0:
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                pos_triples = get_batch_tensor(batch).to(device)
                neg_triples = generate_random_negative_samples(
                    pos_triples, test_dataset.num_entities, all_pos_relations, device)
                loss = model(pos_triples, neg_triples)
                val_losses.append(loss.item())
        avg_val_loss = sum(val_losses) / len(val_losses)
        logger.info(f"Val loss: {{avg_val_loss:.4f}}")
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            # Save embeddings when we have best model
            emb_path = f'/tmp/ctwd_compex_margin_twd_emb_{{ts}}.npz'
            model.save_embeddings(emb_path)
            logger.info(f"New best val: {{best_val_loss:.4f}}, embeddings saved")

    gc.collect()
    torch.cuda.empty_cache()

train_time = time.time() - t0
logger.info(f"Training done in {{train_time:.0f}}s. Best val: {{best_val_loss:.4f}}")

# Copy embeddings file
final_emb = f'/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_compex_margin_twd_emb_{{ts}}.npz'
import shutil
shutil.copy(emb_path, final_emb)

# Save info
info = {{
    'ts': '{ts}',
    'val_loss': best_val_loss,
    'alpha': float(torch.sigmoid(model.alpha).item()),
    'beta': float(torch.sigmoid(model.beta).item()),
    'train_time': train_time,
    'emb_path': final_emb
}}
with open(f'{{log_dir}}/ctwd_compex_margin_twd_info_{{ts}}.json', 'w') as f:
    json.dump(info, f)
logger.info("Info saved")
print("TRAINING_DONE")
EOF'''
    ssh_cmd(client, train_code, timeout=30)
    print("Training script created")

    # Step 3: Create evaluation script (loads embeddings, not full model)
    print("\n=== Creating evaluation script ===")
    eval_code = f'''cat > /root/autodl-tmp/graphrag2/ctwd_kge/scripts/eval_ctwd_compex_margin_twd.py << 'EOF'
#!/root/autodl-tmp/conda_envs/test/bin/python
"""Evaluate C-TWD-CompEx-MarginTWD using saved embeddings (no model needed)."""
import sys, torch, json, gc, numpy as np
sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')
from data.loaders import create_dataloaders

ts = "{ts}"
log_dir = '/root/autodl-tmp/graphrag2/ctwd_kge/logs'

with open(f'{{log_dir}}/ctwd_compex_margin_twd_info_{{ts}}.json', 'r') as f:
    info = json.load(f)
emb_path = info['emb_path']

print(f"Loading embeddings from: {{emb_path}}")
data = np.load(emb_path)
entity_emb = data['entity_emb']
relation_emb = data['relation_emb']
alpha_val = data['alpha']
beta_val = data['beta']
print(f"Loaded entity_emb: {{entity_emb.shape}}, relation_emb: {{relation_emb.shape}}")
print(f"alpha: {{alpha_val:.4f}}, beta: {{beta_val:.4f}}")

device = torch.device('cuda')
_, _, test_loader = create_dataloaders('/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
test_dataset = test_loader.dataset

# Convert to tensors
entity_emb_t = torch.tensor(entity_emb, dtype=torch.float32, device=device)
relation_emb_t = torch.tensor(relation_emb, dtype=torch.float32, device=device)

# Build filter
all_triples_list = list(test_dataset.all_triples_set)
hr_filter = {{}}
for h, r, t in all_triples_list:
    hr_filter.setdefault((h, r), set()).add(t)

test_triples = test_dataset.test_triples
num_entities = test_dataset.num_entities
num_relations = test_dataset.num_relations
num_test = len(test_triples)
ranks = []

print(f"Starting evaluation on {{num_test}} test triples...")

half = 256
with torch.no_grad():
    batch_size = 16
    for start in range(0, num_test, batch_size):
        end = min(start + batch_size, num_test)
        current_batch = end - start

        if start % 250 == 0:
            print(f"  {{start}}/{{num_test}}", flush=True)

        h_tensor = torch.tensor([h for h, r, t in test_triples[start:end]], device=device)
        r_tensor = torch.tensor([r for h, r, t in test_triples[start:end]], device=device)
        t_true = torch.tensor([t for h, r, t in test_triples[start:end]], device=device)

        h_emb = entity_emb_t[h_tensor]
        r_emb = relation_emb_t[r_tensor]

        h_re, h_im = h_emb[:, :half], h_emb[:, half:]
        r_re, r_im = r_emb[:, :half], r_emb[:, half:]

        entity_chunk = 4000
        all_scores_list = []
        for ent_start in range(0, num_entities, entity_chunk):
            ent_end = min(ent_start + entity_chunk, num_entities)
            entity_chunk_embs = entity_emb_t[ent_start:ent_end]

            t_re_exp = entity_chunk_embs[:, :half].unsqueeze(0).expand(current_batch, -1, -1)
            t_im_exp = entity_chunk_embs[:, half:].unsqueeze(0).expand(current_batch, -1, -1)

            score_re = h_re.unsqueeze(1) * r_re.unsqueeze(1) - h_im.unsqueeze(1) * r_im.unsqueeze(1) - t_re_exp
            score_im = h_re.unsqueeze(1) * r_im.unsqueeze(1) + h_im.unsqueeze(1) * r_re.unsqueeze(1) - t_im_exp
            score = torch.sqrt(score_re ** 2 + score_im ** 2 + 1e-12)
            all_scores_list.append(-score.sum(dim=-1))

        all_scores = torch.cat(all_scores_list, dim=1)

        for i in range(current_batch):
            true_t = t_true[i].item()
            h_i, r_i = test_triples[start + i][0], test_triples[start + i][1]
            filtered_tails = hr_filter.get((h_i, r_i), set())
            true_score = all_scores[i, true_t].item()

            sorted_indices = torch.argsort(all_scores[i], descending=True)
            rank = 1
            found = False
            for e in sorted_indices.tolist():
                if e == true_t:
                    ranks.append(rank)
                    found = True
                    break
                if e in filtered_tails:
                    continue
                s = all_scores[i, e].item()
                if s > true_score:
                    rank += 1
                elif s == true_score and e < true_t:
                    rank += 1
            if not found:
                ranks.append(num_entities)

        del h_emb, r_emb, all_scores, all_scores_list
        gc.collect()

reciprocal_ranks = [1.0 / r for r in ranks]
mrr = float(np.mean(reciprocal_ranks))
hits_1 = float(np.mean([1 if r <= 1 else 0 for r in ranks]))
hits_3 = float(np.mean([1 if r <= 3 else 0 for r in ranks]))
hits_10 = float(np.mean([1 if r <= 10 else 0 for r in ranks]))

print(f"FULL TEST MRR: {{mrr:.4f}}, Hits@1: {{hits_1:.4f}}, Hits@3: {{hits_3:.4f}}, Hits@10: {{hits_10:.4f}}")

results = {{
    'model': 'C-TWD-CompEx-MarginTWD',
    'direction': 'B: margin+TWD ONLY',
    'MRR': mrr, 'Hits@1': hits_1, 'Hits@3': hits_3, 'Hits@10': hits_10,
    'val_loss': info['val_loss'],
    'alpha': alpha_val,
    'beta': beta_val,
    'train_time': info['train_time'],
    'log_file': f'{{log_dir}}/ctwd_compex_margin_twd_{{ts}}.log'
}}
with open(f'{{log_dir}}/ctwd_compex_margin_twd_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print("EVALUATION_DONE")
EOF'''
    ssh_cmd(client, eval_code, timeout=30)
    print("Evaluation script created")

    # Step 4: Run training
    print("\n=== Running training (10 epochs) ===")
    cmd = f'cd {PROJECT} && ulimit -n 65535 && timeout 600 {PYTHON} scripts/train_ctwd_compex_margin_twd.py 2>&1'
    out, err = ssh_cmd(client, cmd, timeout=700)
    print(f"Training output:\n{out[-4000:]}")
    if err:
        print(f"Training stderr:\n{err[-500:]}")

    if "TRAINING_DONE" not in out:
        print("WARNING: Training may not have completed")
    else:
        # Step 5: Run evaluation
        print("\n=== Running evaluation ===")
        eval_cmd = f'cd {PROJECT} && ulimit -n 65535 && timeout 600 {PYTHON} scripts/eval_ctwd_compex_margin_twd.py 2>&1'
        eval_out, eval_err = ssh_cmd(client, eval_cmd, timeout=700)
        print(f"Eval output:\n{eval_out[-4000:]}")
        if eval_err:
            print(f"Eval stderr:\n{eval_err[-500:]}")

    # Read final results
    _, stdout, _ = client.exec_command(f'cat {log_dir}/ctwd_compex_margin_twd_results.json 2>/dev/null', timeout=10)
    time.sleep(1)
    results_content = stdout.read().decode()
    if results_content:
        print(f"\n=== FINAL RESULTS ===\n{results_content}")
    else:
        _, stdout, _ = client.exec_command(f'cat {log_dir}/ctwd_compex_margin_twd_info_{ts}.json 2>/dev/null', timeout=10)
        time.sleep(1)
        info_content = stdout.read().decode()
        if info_content:
            print(f"\n=== CHECKPOINT SAVED ===\n{info_content}")

    client.close()
    print("\nDone!")

if __name__ == '__main__':
    main()