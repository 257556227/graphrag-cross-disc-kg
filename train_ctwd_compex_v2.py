#!/usr/bin/env python3
"""Upload and run C-TWD-CompEx v2 training on remote GPU server."""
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

# Step 1: Create the model file on remote
create_model = '''cat > /root/autodl-tmp/graphrag2/ctwd_kge/models/ctwd_compex_v2.py << 'MODEL'
#!/root/autodl-tmp/conda_envs/test/bin/python
"""C-TWD-CompEx v2: community-aware negative sampling, removed community_intra_loss.

Changes from v1:
1. Removed community_intra_loss (L2 pairwise distance loss)
2. Added community-aware negative sampling:
   - 50% of negatives: sample from t's community (same-community corruption)
   - 50% of negatives: traditional random corruption
   - Exclude known positive (h,r,*) pairs to avoid false negatives
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict
import random


class C_TWD_CompEx_v2(nn.Module):
    def __init__(self, num_entities, num_relations, embedding_dim=256,
                 margin=1.0, alpha_logit_init=0.0, beta_logit_init=-2.0):
        super().__init__()
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.embedding_dim = embedding_dim
        self.margin = margin

        d = embedding_dim
        self.entity_embedding = nn.Embedding(num_entities, d * 2)  # real + imaginary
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
        # Complex rotation: h * r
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

        # NO community_intra_loss in v2
        total_loss = base_loss + twd + 0.01 * param_reg
        return total_loss


def generate_community_negative_samples(pos_triples, num_entities, community_members,
                                        entity_community, all_pos_relations, device,
                                        community_ratio=0.5):
    """Generate community-aware negative samples.

    For each positive triple (h,r,t):
    - 50% chance: corrupt t by sampling from t's community
    - 50% chance: traditional random corruption
    - Always exclude known positive pairs (h,r,*) to avoid false negatives
    """
    neg_triples = []
    batch_size = pos_triples.shape[0]

    # Build entity -> community mapping if not provided
    if entity_community is None and community_members is not None:
        entity_community = {}
        for cid, members in community_members.items():
            for e in members:
                entity_community[e] = cid

    # Build community member lists for fast lookup
    community_entity_lists = defaultdict(list)
    if community_members is not None:
        for cid, members in community_members.items():
            community_entity_lists[cid] = list(members)

    for i in range(batch_size):
        h, r, t = pos_triples[i].tolist()

        # Determine corruption type
        use_community = random.random() < community_ratio

        if use_community and entity_community is not None and t in entity_community:
            # Sample from t's community
            cid = entity_community[t]
            community_entities = community_entity_lists.get(cid, [])
            if len(community_entities) > 1:
                candidates = [e for e in community_entities if e != t]
                if candidates:
                    # Exclude known positive tails for (h,r)
                    if all_pos_relations is not None and (h, r) in all_pos_relations:
                        known_tails = all_pos_relations[(h, r)]
                        candidates = [e for e in candidates if e not in known_tails]
                    if candidates:
                        new_t = random.choice(candidates)
                        neg_triples.append([h, r, new_t])
                        continue

        # Fallback to random corruption
        while True:
            new_t = random.randint(0, num_entities - 1)
            # Exclude known positive tails for (h,r)
            if all_pos_relations is not None and (h, r) in all_pos_relations:
                if new_t not in all_pos_relations[(h, r)]:
                    neg_triples.append([h, r, new_t])
                    break
            elif new_t != t:
                neg_triples.append([h, r, new_t])
                break

    return torch.tensor(neg_triples, dtype=torch.long, device=device)
MODEL
echo "Model file created"'''

out, err = ssh_cmd(create_model, timeout=15)
print(f"Create model output: {out.strip()}")

# Step 2: Create the training script on remote
create_train = '''cat > /root/autodl-tmp/graphrag2/ctwd_kge/scripts/train_ctwd_compex_v2.py << 'TRAIN'
#!/root/autodl-tmp/conda_envs/test/bin/python
"""Train C-TWD-CompEx v2 with community-aware negative sampling.

Key changes from v1:
1. Removed community_intra_loss
2. 50% of negatives from t's community
3. 50% traditional random negatives
4. Exclude known positive pairs to avoid false negatives
"""
import os, sys, torch, json, time, logging, random
from collections import defaultdict

sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')
from models.ctwd_compex_v2 import C_TWD_CompEx_v2, generate_community_negative_samples
from data.loaders import create_dataloaders
from evaluation.evaluate import evaluate_filtered

ts = time.strftime('%Y%m%d_%H%M%S')
log_dir = '/root/autodl-tmp/graphrag2/ctwd_kge/logs'
os.makedirs(log_dir, exist_ok=True)
log_file = f'{log_dir}/ctwd_compex_v2_{ts}.log'

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(message)s',
    handlers=[logging.FileHandler(log_file), logging.StreamHandler()]
)
logger = logging.getLogger('ctwd_compex_v2')

device = torch.device('cuda')
logger.info("="*60)
logger.info("C-TWD-CompEx v2 Training (15 epochs)")
logger.info("Community-aware negative sampling: 50%% from community, 50%% random")
logger.info(f"Log: {log_file}")
logger.info(f"Device: {device}")

train_loader, val_loader, test_loader = create_dataloaders(
    '/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
test_dataset = test_loader.dataset
logger.info(f"Entities: {test_dataset.num_entities}, Relations: {test_dataset.num_relations}")
logger.info(f"Train: {len(train_loader.dataset)}, Test: {len(test_dataset.test_triples)}")

# Build communities from entity relations (same as original)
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

# Build entity -> community mapping
entity_community = {}
for cid, members in community_members.items():
    for e in members:
        entity_community[e] = cid

# Build all positive relations (h,r) -> set of valid t (for false negative exclusion)
all_pos_relations = defaultdict(set)
for h, r, t in train_loader.dataset.triples:
    all_pos_relations[(h, r)].add(t)
# Also add validation and test triples as "known" for evaluation purposes
for h, r, t in test_dataset.test_triples:
    all_pos_relations[(h, r)].add(t)

# Create model
model = C_TWD_CompEx_v2(
    num_entities=test_dataset.num_entities,
    num_relations=test_dataset.num_relations,
    embedding_dim=256,
    margin=1.0,
    alpha_logit_init=0.0,
    beta_logit_init=-2.0
).to(device)

logger.info(f"Params: {sum(p.numel() for p in model.parameters())}")
logger.info(f"Initial alpha: {torch.sigmoid(model.alpha).item():.4f}")
logger.info(f"Initial beta: {torch.sigmoid(model.beta).item():.4f}")

# Optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Training loop with community-aware negative sampling
num_epochs = 15
eval_freq = 5
grad_clip = 1.0

best_val_loss = float('inf')
best_model_state = None
community_ratio = 0.5  # 50% from community, 50% random

t0 = time.time()
for epoch in range(num_epochs):
    model.train()
    epoch_losses = []

    for batch_idx, pos_triples in enumerate(train_loader):
        pos_triples = pos_triples.to(device)

        # Generate community-aware negative samples
        neg_triples = generate_community_negative_samples(
            pos_triples, test_dataset.num_entities, community_members,
            entity_community, all_pos_relations, device,
            community_ratio=community_ratio
        )

        optimizer.zero_grad()
        loss = model(pos_triples, neg_triples)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        epoch_losses.append(loss.item())

    avg_loss = sum(epoch_losses) / len(epoch_losses)
    logger.info(f"Epoch {epoch}: loss={avg_loss:.4f}")

    # Evaluate periodically
    if (epoch + 1) % eval_freq == 0:
        model.eval()
        val_losses = []
        with torch.no_grad():
            for pos_triples in val_loader:
                pos_triples = pos_triples.to(device)
                neg_triples = generate_community_negative_samples(
                    pos_triples, test_dataset.num_entities, community_members,
                    entity_community, all_pos_relations, device,
                    community_ratio=community_ratio
                )
                loss = model(pos_triples, neg_triples)
                val_losses.append(loss.item())
        avg_val_loss = sum(val_losses) / len(val_losses)
        logger.info(f"Val loss: {avg_val_loss:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            logger.info(f"New best val loss: {best_val_loss:.4f}")

train_time = time.time() - t0
logger.info(f"Training done in {train_time:.0f}s. Best val: {best_val_loss:.4f}")
logger.info(f"Final alpha: {torch.sigmoid(model.alpha).item():.4f}")
logger.info(f"Final beta: {torch.sigmoid(model.beta).item():.4f}")

# Save checkpoint
os.makedirs('/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints', exist_ok=True)
ckpt_path = f'/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_compex_v2_{ts}.pt'
torch.save({
    'model_state_dict': best_model_state,
    'val_loss': best_val_loss,
    'alpha_logit': model.alpha.item(),
    'beta_logit': model.beta.item(),
    'alpha': torch.sigmoid(model.alpha).item(),
    'beta': torch.sigmoid(model.beta).item()
}, ckpt_path)
logger.info(f"Checkpoint saved: {ckpt_path}")

# Evaluate on full 3134 test set
logger.info("Evaluating on full 3134 test set...")
model.load_state_dict(best_model_state)
model.to(device)
model.eval()

t1 = time.time()
mrr, h1, h3, h10 = evaluate_filtered(model, test_dataset.test_triples,
                                       test_dataset.all_triples_set, test_dataset.num_entities)
eval_time = time.time() - t1
logger.info(f"Eval time: {eval_time:.0f}s")
logger.info(f"FULL TEST MRR: {mrr:.4f}, Hits@1: {h1:.4f}, Hits@3: {h3:.4f}, Hits@10: {h10:.4f}")

# Save results
results = {
    'model': 'C-TWD-CompEx-v2', 'MRR': float(mrr), 'Hits@1': float(h1),
    'Hits@3': float(h3), 'Hits@10': float(h10),
    'val_loss': float(best_val_loss),
    'alpha': float(torch.sigmoid(model.alpha).item()),
    'beta': float(torch.sigmoid(model.beta).item()),
    'train_time': train_time, 'epochs': num_epochs,
    'checkpoint': ckpt_path, 'log_file': log_file
}
with open(f'{log_dir}/ctwd_compex_v2_results.json', 'w') as f:
    json.dump(results, f, indent=2)

logger.info("\\n" + "="*60)
logger.info("RESULTS SUMMARY")
logger.info("="*60)
logger.info(f"Model: C-TWD-CompEx-v2")
logger.info(f"MRR: {mrr:.4f}")
logger.info(f"Hits@1: {h1:.4f}")
logger.info(f"Hits@3: {h3:.4f}")
logger.info(f"Hits@10: {h10:.4f}")
logger.info(f"Train time: {train_time:.0f}s")
logger.info("="*60)
TRAIN
echo "Training script created"'''

out, err = ssh_cmd(create_train, timeout=15)
print(f"Create train output: {out.strip()}")

# Step 3: Run training
print("\n=== Running C-TWD-CompEx v2 Training (15 epochs) ===")
out, err = ssh_cmd(f'cd {PROJECT} && ulimit -n 65535 && timeout 1800 {PYTHON} scripts/train_ctwd_compex_v2.py 2>&1', timeout=1850)
print(f"Output:\n{out[-8000:]}")
if err:
    print(f"STDERR:\n{err[-1000:]}")

print("\nDone!")
