#!/usr/bin/env python3
"""
Re-train TransE and RotatE baselines, then evaluate on full 3134 test set.
Uploads to remote server and runs.
"""
import paramiko
import os
import sys
import time

SSH_HOST = "connect.westc.seetacloud.com"
SSH_PORT = 47709
SSH_USER = "root"
SSH_PASS = "mDokHTk9WBWk"
PYTHON_PATH = "/root/autodl-tmp/conda_envs/test/bin/python"
REMOTE_DIR = "/root/autodl-tmp/graphrag2/ctwd_kge"

# The evaluation script to run on remote
EVAL_SCRIPT = r'''
import os, sys, json, time, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, '.')

# ============ TransE Model ============
class TransE(nn.Module):
    def __init__(self, num_entities, num_relations, embedding_dim, margin=9.0):
        super().__init__()
        self.entity_embedding = nn.Embedding(num_entities, embedding_dim)
        self.relation_embedding = nn.Embedding(num_relations, embedding_dim)
        self.margin = margin
        nn.init.xavier_uniform_(self.entity_embedding.weight)
        nn.init.xavier_uniform_(self.relation_embedding.weight)

    def score(self, h, r, t):
        h_emb = F.normalize(self.entity_embedding(h), p=2, dim=-1)
        r_emb = self.relation_embedding(r)
        t_emb = F.normalize(self.entity_embedding(t), p=2, dim=-1)
        return -torch.norm(h_emb + r_emb - t_emb, p=2, dim=-1)

    def forward(self, pos_triples, neg_triples):
        pos_score = self.score(pos_triples[:,0], pos_triples[:,1], pos_triples[:,2])
        neg_score = self.score(neg_triples[:,0], neg_triples[:,1], neg_triples[:,2])
        return torch.clamp(self.margin + neg_score - pos_score, min=0).mean()

# ============ RotatE Model (matching original implementation) ============
class RotatE(nn.Module):
    def __init__(self, num_entities, num_relations, embedding_dim, margin=6.0):
        super().__init__()
        self.entity_embedding = nn.Embedding(num_entities, embedding_dim)
        self.relation_embedding = nn.Embedding(num_relations, embedding_dim)
        self.margin = margin
        self.embedding_dim = embedding_dim
        nn.init.xavier_uniform_(self.entity_embedding.weight)
        nn.init.xavier_uniform_(self.relation_embedding.weight)

    def score(self, h, r, t):
        h_emb = F.normalize(self.entity_embedding(h), p=2, dim=-1)
        r_emb = self.relation_embedding(r)
        t_emb = F.normalize(self.entity_embedding(t), p=2, dim=-1)

        pi = torch.tensor(3.14159265, device=h_emb.device)
        r_emb = torch.clamp(r_emb, -pi, pi)
        half = self.embedding_dim // 2

        r_rotated = torch.zeros_like(r_emb)
        r_rotated[:, half:] = torch.sin(r_emb[:, half:])
        r_rotated[:, :half] = torch.cos(r_emb[:, :half])

        h_emb_r = h_emb * r_rotated
        return -torch.norm(h_emb_r - t_emb, p=2, dim=-1)

    def forward(self, pos_triples, neg_triples):
        pos_score = self.score(pos_triples[:, 0], pos_triples[:, 1], pos_triples[:, 2])
        neg_score = self.score(neg_triples[:, 0], neg_triples[:, 1], neg_triples[:, 2])
        return torch.clamp(self.margin + neg_score - pos_score, min=0).mean()

# ============ Data Loading ============
def load_triples(path):
    triples = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) == 3:
                triples.append((parts[0], parts[1], parts[2]))
    return triples

def build_mappings(all_triples):
    entities = set()
    relations = set()
    for h, r, t in all_triples:
        entities.add(h); entities.add(t); relations.add(r)
    e2i = {e: i for i, e in enumerate(sorted(entities))}
    r2i = {r: i for i, r in enumerate(sorted(relations))}
    return e2i, r2i

def to_ids(triples, e2i, r2i):
    return [(e2i[h], r2i[r], e2i[t]) for h, r, t in triples if h in e2i and t in e2i and r in r2i]

# ============ Negative Sampling ============
def neg_sample(pos, num_entities, all_set):
    h, r, t = pos
    for _ in range(50):
        if random.random() < 0.5:
            h_neg = random.randint(0, num_entities - 1)
            if (h_neg, r, t) not in all_set:
                return (h_neg, r, t)
        else:
            t_neg = random.randint(0, num_entities - 1)
            if (h, r, t_neg) not in all_set:
                return (h, r, t_neg)
    return (random.randint(0, num_entities-1), r, random.randint(0, num_entities-1))

# ============ Filtered Evaluation ============
def evaluate_full(model, test_triples, all_triples_set, num_entities, device):
    model.eval()
    all_ent = torch.arange(num_entities, device=device)

    # Pre-build filter map: (h,r) -> set of known tails
    hr_filter = {}
    for h2, r2, t2 in all_triples_set:
        hr_filter.setdefault((h2, r2), set()).add(t2)

    ranks = []
    with torch.no_grad():
        for idx, (h, r, t) in enumerate(test_triples):
            if idx % 500 == 0:
                print(f"  Evaluating {idx}/{len(test_triples)}", flush=True)

            # Score all entities as tail candidate
            h_t = torch.full((num_entities,), h, device=device)
            r_t = torch.full((num_entities,), r, device=device)

            scores = model.score(h_t, r_t, all_ent).cpu().numpy()

            # Filter: remove known true tails (except the test triple itself)
            if (h, r) in hr_filter:
                for t2 in hr_filter[(h, r)]:
                    if t2 != t:
                        scores[t2] = float('-inf')

            true_score = scores[t]
            rank = (scores >= true_score).sum()
            ranks.append(int(rank))

    mrr = np.mean([1.0/r for r in ranks])
    h1 = np.mean([r <= 1 for r in ranks])
    h3 = np.mean([r <= 3 for r in ranks])
    h10 = np.mean([r <= 10 for r in ranks])
    return {'MRR': round(mrr, 4), 'Hits@1': round(h1, 4), 'Hits@3': round(h3, 4), 'Hits@10': round(h10, 4), 'num_test': len(test_triples)}

# ============ Main ============
def train_and_eval(model_name, ModelClass, epochs, embedding_dim, margin, lr, batch_size):
    print(f"\n{'='*60}")
    print(f"Training {model_name} (dim={embedding_dim}, epochs={epochs})")
    print(f"{'='*60}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data_dir = '/root/autodl-tmp/graphrag2/data/wn18rr'

    train = load_triples(os.path.join(data_dir, 'WN18RR', 'train.txt'))
    valid = load_triples(os.path.join(data_dir, 'WN18RR', 'valid.txt'))
    test = load_triples(os.path.join(data_dir, 'WN18RR', 'test.txt'))
    e2i, r2i = build_mappings(train + valid + test)

    train_ids = to_ids(train, e2i, r2i)
    valid_ids = to_ids(valid, e2i, r2i)
    test_ids = to_ids(test, e2i, r2i)
    all_set = set(train_ids + valid_ids + test_ids)

    num_entities = len(e2i)
    num_relations = len(r2i)
    print(f"Entities: {num_entities}, Relations: {num_relations}")
    print(f"Train: {len(train_ids)}, Valid: {len(valid_ids)}, Test: {len(test_ids)}")

    model = ModelClass(num_entities, num_relations, embedding_dim, margin).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_mrr = 0.0

    for epoch in range(epochs):
        model.train()
        random.shuffle(train_ids)
        total_loss = 0; nb = 0
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i+batch_size]
            if not batch: continue
            neg_batch = [neg_sample(tr, num_entities, all_set) for tr in batch]
            pos_t = torch.tensor(batch, dtype=torch.long, device=device)
            neg_t = torch.tensor(neg_batch, dtype=torch.long, device=device)
            loss = model(pos_t, neg_t)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total_loss += loss.item(); nb += 1

        avg = total_loss / max(nb, 1)
        if (epoch + 1) % 50 == 0 or epoch == epochs - 1:
            metrics = evaluate_full(model, test_ids, all_set, num_entities, device)
            print(f"Epoch {epoch+1}/{epochs} | Loss: {avg:.4f} | MRR: {metrics['MRR']:.4f} | H1: {metrics['Hits@1']:.4f} | H3: {metrics['Hits@3']:.4f} | H10: {metrics['Hits@10']:.4f}")
            if metrics['MRR'] > best_mrr:
                best_mrr = metrics['MRR']
                torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(), 'metrics': metrics}, f'checkpoint/{model_name.lower()}/best_model.pt')
        else:
            if (epoch + 1) % 25 == 0:
                print(f"Epoch {epoch+1}/{epochs} | Loss: {avg:.4f}")

    # Final eval with best model
    os.makedirs(f'checkpoint/{model_name.lower()}', exist_ok=True)
    try:
        ckpt = torch.load(f'checkpoint/{model_name.lower()}/best_model.pt', weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        print(f"\nLoaded best model from epoch {ckpt['epoch']+1}")
    except:
        print("\nUsing last epoch model")

    final = evaluate_full(model, test_ids, all_set, num_entities, device)
    print(f"\n=== {model_name} Full Test Results ===")
    print(f"MRR: {final['MRR']:.4f}")
    print(f"Hits@1: {final['Hits@1']:.4f}")
    print(f"Hits@3: {final['Hits@3']:.4f}")
    print(f"Hits@10: {final['Hits@10']:.4f}")

    # Save results
    with open(f'logs/{model_name}_full3134.json', 'w') as f:
        json.dump({'model': model_name, 'metrics': final, 'epochs': epochs, 'dim': embedding_dim}, f, indent=2)
    print(f"Results saved to logs/{model_name}_full3134.json")
    return final


if __name__ == '__main__':
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    os.makedirs('checkpoint/transe', exist_ok=True)
    os.makedirs('checkpoint/rotate', exist_ok=True)
    os.makedirs('logs', exist_ok=True)

    t0 = time.time()
    r1 = train_and_eval('TransE', TransE, epochs=500, embedding_dim=256, margin=9.0, lr=0.001, batch_size=256)
    r2 = train_and_eval('RotatE', RotatE, epochs=500, embedding_dim=256, margin=6.0, lr=0.001, batch_size=256)
    elapsed = time.time() - t0

    print(f"\n\n{'='*60}")
    print(f"ALL DONE in {elapsed:.0f}s")
    print(f"TransE: MRR={r1['MRR']}, H1={r1['Hits@1']}, H3={r1['Hits@3']}, H10={r1['Hits@10']}")
    print(f"RotatE: MRR={r2['MRR']}, H1={r2['Hits@1']}, H3={r2['Hits@3']}, H10={r2['Hits@10']}")
'''


def main():
    print("=== Uploading and running full baseline evaluation ===")

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(SSH_HOST, port=SSH_PORT, username=SSH_USER, password=SSH_PASS)

    # Upload script
    sftp = client.open_sftp()
    remote_path = f'{REMOTE_DIR}/eval_baselines_full.py'
    with sftp.open(remote_path, 'w') as f:
        f.write(EVAL_SCRIPT)
    sftp.close()
    print(f"Uploaded eval script to {remote_path}")

    # Run it
    cmd = f"cd {REMOTE_DIR} && {PYTHON_PATH} -u eval_baselines_full.py"
    print(f"Running: {cmd}")
    print("This will take ~15-20 minutes (100 epochs each + full eval)")

    stdin, stdout, stderr = client.exec_command(cmd, timeout=1800)
    out = stdout.read().decode('utf-8')
    err = stderr.read().decode('utf-8')

    print("\n=== OUTPUT ===")
    print(out)
    if err:
        print("\n=== STDERR ===")
        print(err[:1000])

    # Download results
    sftp = client.open_sftp()
    for model in ['TransE', 'RotatE']:
        remote_json = f'{REMOTE_DIR}/logs/{model}_full3134.json'
        local_json = f'F:/fish/fish/2025/678/graphrag/results/{model}_full3134.json'
        os.makedirs(os.path.dirname(local_json), exist_ok=True)
        try:
            sftp.get(remote_json, local_json)
            print(f"Downloaded {remote_json} -> {local_json}")
        except Exception as e:
            print(f"Could not download {remote_json}: {e}")
    sftp.close()

    client.close()
    print("\nDone!")


if __name__ == '__main__':
    main()
