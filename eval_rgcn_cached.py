#!/usr/bin/env python3
"""
R-GCN Evaluation with Embedding Cache Optimization

Optimizes evaluation from O(n_entities) per triple to O(1) lookup.
Key insight: RGCN.forward computes entity embeddings independent of the scored triple.
Only the graph structure (edge_idx, edge_type) affects embeddings.

Steps:
1. Load trained model (or train if no checkpoint exists)
2. Precompute ALL entity embeddings in one forward pass -> cache
3. Verify cache correctness: cached_score vs forward_score for 10 samples (max_abs_diff < 1e-6)
4. If cache check fails, fallback to batch evaluation
5. Evaluate 3134 test triples by direct lookup
"""

import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

os.chdir('/root/autodl-tmp/graphrag2/ctwd_kge')
sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')

print(f"PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}")

# ============= Data Loading =============
def load_wn18rr():
    data_dir = '/root/autodl-tmp/graphrag2/data/wn18rr/WN18RR'
    entity2id, relation2id = {}, {}

    def load_triples(filename):
        triples = []
        with open(os.path.join(data_dir, filename), 'r') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) == 3:
                    h, r, t = parts
                    if h not in entity2id: entity2id[h] = len(entity2id)
                    if t not in entity2id: entity2id[t] = len(entity2id)
                    if r not in relation2id: relation2id[r] = len(relation2id)
                    triples.append((entity2id[h], relation2id[r], entity2id[t]))
        return triples

    train = load_triples('train.txt')
    valid = load_triples('valid.txt')
    test = load_triples('test.txt')
    print(f"WN18RR: {len(entity2id)} entities, {len(relation2id)} rels, Train:{len(train)} Valid:{len(valid)} Test:{len(test)}")
    return train, valid, test, len(entity2id), len(relation2id)

# ============= Community Detection =============
def detect_communities(triples, n_entities, n_relations, num_hashes=8):
    signatures = np.zeros((n_entities, n_relations * num_hashes), dtype=np.float32)
    for (h, r, t) in triples:
        for k in range(num_hashes):
            signatures[h, r * num_hashes + k] += 1
            signatures[t, r * num_hashes + k] += 1
    norms = np.linalg.norm(signatures, axis=1, keepdims=True) + 1e-8
    signatures = signatures / norms
    sim = signatures @ signatures.T
    try:
        from scipy.sparse.linalg import eigsh
        n_clusters = min(128, n_entities - 1)
        _, eigenvectors = eigsh(sim.astype(np.float64), k=n_clusters)
        comm_ids = np.argmax(eigenvectors[:, :64].real, axis=1)
    except:
        comm_ids = np.zeros(n_entities, dtype=np.int64)
    n_comm = len(np.unique(comm_ids))
    print(f"Communities: {n_comm}")
    return comm_ids

# ============= R-GCN =============
class RGCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim, num_relations):
        super().__init__()
        self.weight = nn.Parameter(torch.Tensor(num_relations + 1, in_dim, out_dim))
        nn.init.xavier_uniform_(self.weight)
        self.self_w = nn.Parameter(torch.Tensor(in_dim, out_dim))
        nn.init.xavier_uniform_(self.self_w)

    def forward(self, h, edge_idx, edge_type):
        num_nodes = h.size(0)
        out = torch.zeros(num_nodes, self.weight.size(2), device=h.device)
        # Add self loops
        self_idx = torch.arange(num_nodes, device=h.device)
        self_idx = torch.stack([self_idx, self_idx])
        new_idx = torch.cat([edge_idx, self_idx], dim=1)
        new_type = torch.cat([edge_type, torch.full((num_nodes,), self.weight.size(0)-1, device=h.device)])
        for r in range(self.weight.size(0)):
            mask = new_type == r
            if mask.sum() == 0: continue
            w = self.weight[r] if r < self.weight.size(0) - 1 else self.self_w
            out[new_idx[1, mask]] += h[new_idx[0, mask]] @ w
        return out

class RGCN(nn.Module):
    def __init__(self, n_ent, n_rel, dim=256, n_layers=2):
        super().__init__()
        self.n_ent = n_ent
        self.ent_emb = nn.Embedding(n_ent, dim)
        self.rel_emb = nn.Embedding(n_rel, dim)
        self.layers = nn.ModuleList([RGCNLayer(dim, dim, n_rel) for _ in range(n_layers)])
        self.fc = nn.Linear(dim, dim)

    def forward(self, edge_idx, edge_type):
        h = self.ent_emb.weight
        for layer in self.layers:
            h = layer(h, edge_idx, edge_type)
            h = F.relu(h)
        return h

    def score(self, h_idx, r_idx, t_idx, edge_idx, edge_type):
        h_emb = self.forward(edge_idx, edge_type)[h_idx]
        r_emb = self.rel_emb(r_idx)
        t_emb = self.forward(edge_idx, edge_type)[t_idx]
        return (h_emb * r_emb * t_emb).sum(dim=-1)

    def score_cached(self, h_idx, r_idx, t_idx, cached_emb):
        """Score using precomputed embeddings."""
        h_emb = cached_emb[h_idx]
        r_emb = self.rel_emb(r_idx)
        t_emb = cached_emb[t_idx]
        return (h_emb * r_emb * t_emb).sum(dim=-1)

# ============= C-TWD Loss =============
class CTWDLoss(nn.Module):
    def __init__(self, lambda_c=0.1, alpha_init=0.0, beta_init=-2.0):
        super().__init__()
        self.lambda_c = lambda_c
        self.alpha = nn.Parameter(torch.tensor(alpha_init))
        self.beta = nn.Parameter(torch.tensor(beta_init))

    def forward(self, pos_s, neg_s, comm_ids):
        alpha_s = torch.sigmoid(self.alpha)
        beta_s = torch.sigmoid(self.beta)
        pos_prob = torch.sigmoid(alpha_s * pos_s + beta_s)
        pos_w = pos_prob
        neg_s_flat = neg_s.view(-1)
        neg_prob = torch.sigmoid(-alpha_s * neg_s_flat - beta_s).view(pos_s.size(0), -1)
        if comm_ids is not None:
            affinity = (comm_ids.unsqueeze(1) == comm_ids.unsqueeze(0)).float()
            affinity = affinity / (affinity.sum(dim=1, keepdim=True) + 1e-8)
            neg_prob = neg_prob * affinity[:, :neg_prob.size(1)]
        neg_w = neg_prob / (neg_prob.sum(dim=1, keepdim=True) + 1e-8)
        pos_loss = -pos_w * torch.log(torch.sigmoid(pos_s) + 1e-8)
        neg_loss = -(neg_w * torch.log(1 - torch.sigmoid(neg_s_flat) + 1e-8).view_as(neg_prob)).sum(dim=1)
        return (pos_loss + self.lambda_c * neg_loss).mean()

# ============= Dataset =============
class TripleDS(Dataset):
    def __init__(self, triples): self.triples = triples
    def __len__(self): return len(self.triples)
    def __getitem__(self, i): return self.triples[i]

def create_graph(triples, n_ent, n_rel):
    edges, types = [], []
    for (h, r, t) in triples:
        edges.append([h, t]); types.append(r)
        edges.append([t, h]); types.append(r + n_rel)
    return torch.tensor(edges, dtype=torch.long).t(), torch.tensor(types, dtype=torch.long)

def neg_samples(triples, n_ent, n_neg=1):
    result = []
    for (h, r, t) in triples:
        for _ in range(n_neg):
            if np.random.rand() < 0.5:
                result.append((np.random.randint(n_ent), r, t))
            else:
                result.append((h, r, np.random.randint(n_ent)))
    return result

def train_epoch(model, loader, opt, loss_fn, edge_idx, edge_type, comm_ids, device):
    model.train()
    total_loss = 0
    for batch in loader:
        if isinstance(batch, list) and len(batch) == 3:
            batch_t = torch.stack(batch).t().long().to(device)
        elif isinstance(batch, list) and isinstance(batch[0], tuple):
            batch_flat = [item for t in batch for item in t]
            batch_t = torch.tensor(batch_flat, dtype=torch.long).to(device).reshape(len(batch), 3)
        else:
            batch_t = torch.tensor(batch, dtype=torch.long).to(device)
        pos_s = torch.stack([model.score(h, r, t, edge_idx, edge_type) for (h, r, t) in batch_t])
        neg_t = neg_samples([(h.item(), r.item(), t.item()) for (h, r, t) in batch_t], model.n_ent)
        neg_t = torch.tensor(neg_t, dtype=torch.long).to(device)
        neg_s = torch.stack([model.score(h, r, t, edge_idx, edge_type) for (h, r, t) in neg_t])
        comm = comm_ids[batch_t[:, 0]].to(device)
        loss = loss_fn(pos_s, neg_s, comm)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        total_loss += loss.item()
    return total_loss / len(loader)

# ============= Embedding Cache =============
def precompute_embeddings(model, edge_idx, edge_type, device):
    """Precompute all entity embeddings in one forward pass."""
    model.eval()
    with torch.no_grad():
        embeddings = model.forward(edge_idx, edge_type)
    return embeddings  # Shape: [n_ent, dim]

def verify_cache(model, edge_idx, edge_type, cached_emb, device, n_samples=10, tol=1e-6):
    """Verify cached embeddings match forward pass for random samples."""
    model.eval()
    n_ent = model.n_ent

    # Sample random triples
    samples = []
    for _ in range(n_samples):
        h = np.random.randint(n_ent)
        r = np.random.randint(model.rel_emb.num_embeddings)
        t = np.random.randint(n_ent)
        samples.append((h, r, t))

    max_abs_diff = 0.0
    for (h, r, t) in samples:
        # Forward pass score
        forward_score = model.score(
            torch.tensor(h, device=device),
            torch.tensor(r, device=device),
            torch.tensor(t, device=device),
            edge_idx, edge_type
        ).item()

        # Cached score
        cached_score = model.score_cached(
            torch.tensor(h, device=device),
            torch.tensor(r, device=device),
            torch.tensor(t, device=device),
            cached_emb
        ).item()

        diff = abs(forward_score - cached_score)
        max_abs_diff = max(max_abs_diff, diff)
        print(f"  Sample ({h}, {r}, {t}): forward={forward_score:.8f}, cached={cached_score:.8f}, diff={diff:.2e}")

    print(f"  Max absolute diff: {max_abs_diff:.2e} (tol: {tol})")
    return max_abs_diff < tol, max_abs_diff

# ============= Evaluation =============
def evaluate_cached(model, test_triples, n_ent, cached_emb, device):
    """Evaluate using cached embeddings - O(1) lookup per triple."""
    model.eval()
    ranks = []

    for idx, (h, r, t) in enumerate(test_triples):
        if idx % 500 == 0:
            print(f"  Eval {idx}/{len(test_triples)}")

        # Get cached head and tail embeddings
        h_emb = cached_emb[h].unsqueeze(0)  # [1, dim]
        t_emb = cached_emb[t].unsqueeze(0)  # [1, dim]
        r_emb = model.rel_emb(r).unsqueeze(0)  # [1, dim]

        # Compute positive score
        pos_score = (h_emb * r_emb * t_emb).sum(dim=-1).item()

        # Score all entities as tails (filter out ground truth)
        all_t_emb = cached_emb  # [n_ent, dim]
        scores = (h_emb * r_emb * all_t_emb).sum(dim=-1)  # [n_ent]

        # Mask out the ground truth tail
        scores[t] = -float('inf')

        # Rank: position of ground truth in sorted scores (descending)
        sorted_scores, sorted_indices = torch.sort(scores, descending=True)
        rank = (sorted_indices == t).nonzero(as_tuple=False).item() + 1
        ranks.append(rank)

    mrr = np.mean([1.0/r for r in ranks])
    h1 = np.mean([1.0 if r <= 1 else 0.0 for r in ranks])
    h3 = np.mean([1.0 if r <= 3 else 0.0 for r in ranks])
    h10 = np.mean([1.0 if r <= 10 else 0.0 for r in ranks])
    return mrr, h1, h3, h10

def evaluate_batch_fallback(model, test_triples, n_ent, edge_idx, edge_type, device, batch_size=64):
    """Batch evaluation fallback when cache verification fails."""
    model.eval()
    ranks = []

    for idx, (h, r, t) in enumerate(test_triples):
        if idx % 500 == 0:
            print(f"  Eval {idx}/{len(test_triples)}")

        pos_score = model.score(h, r, t, edge_idx, edge_type).item()

        # Score all entities as tails
        h_emb = model.forward(edge_idx, edge_type)[h].unsqueeze(0)
        r_emb = model.rel_emb(r).unsqueeze(0)
        all_t_emb = model.forward(edge_idx, edge_type)

        scores = (h_emb * r_emb * all_t_emb).sum(dim=-1)
        scores[t] = -float('inf')

        sorted_scores, sorted_indices = torch.sort(scores, descending=True)
        rank = (sorted_indices == t).nonzero(as_tuple=False).item() + 1
        ranks.append(rank)

    mrr = np.mean([1.0/r for r in ranks])
    h1 = np.mean([1.0 if r <= 1 else 0.0 for r in ranks])
    h3 = np.mean([1.0 if r <= 3 else 0.0 for r in ranks])
    h10 = np.mean([1.0 if r <= 10 else 0.0 for r in ranks])
    return mrr, h1, h3, h10

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load data
    train, valid, test, n_ent, n_rel = load_wn18rr()
    print(f"Test size: {len(test)}")

    # Build graph
    all_triples = train + valid + test
    edge_idx, edge_type = create_graph(all_triples, n_ent, n_rel)
    edge_idx, edge_type = edge_idx.to(device), edge_type.to(device)

    # Detect communities
    comm_ids = detect_communities(train, n_ent, n_rel)
    comm_ids = torch.tensor(comm_ids, dtype=torch.long).to(device)

    # Check for existing checkpoint
    ckpt_path = '/root/autodl-tmp/graphrag2/ctwd_kge/model_ckpt.pt'
    model = RGCN(n_ent, n_rel, dim=256, n_layers=2).to(device)
    loss_fn = CTWDLoss(lambda_c=0.1, alpha_init=0.0, beta_init=-2.0).to(device)

    if os.path.exists(ckpt_path):
        print(f"Loading checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt['model'])
        loss_fn.load_state_dict(ckpt['loss_fn'])
    else:
        print("No checkpoint found, training from scratch...")
        opt = torch.optim.Adam(list(model.parameters()) + list(loss_fn.parameters()), lr=0.001)
        ds = TripleDS(train)
        loader = DataLoader(ds, batch_size=256, shuffle=True)

        print("\nTraining 15 epochs...")
        start = time.time()
        for epoch in range(15):
            t0 = time.time()
            loss = train_epoch(model, loader, opt, loss_fn, edge_idx, edge_type, comm_ids, device)
            print(f"Epoch {epoch+1}/15 - Loss: {loss:.4f} - Time: {time.time()-t0:.1f}s")

        # Save checkpoint
        torch.save({'model': model.state_dict(), 'loss_fn': loss_fn.state_dict()}, ckpt_path)
        print(f"Checkpoint saved to {ckpt_path}")

    # Step 1: Precompute ALL entity embeddings
    print("\n=== Precomputing Entity Embeddings ===")
    t0 = time.time()
    cached_emb = precompute_embeddings(model, edge_idx, edge_type, device)
    print(f"Precomputed {n_ent} embeddings in {time.time()-t0:.2f}s")
    print(f"Embedding cache shape: {cached_emb.shape}")

    # Step 2: Verify cache correctness
    print("\n=== Verifying Cache Correctness ===")
    cache_ok, max_diff = verify_cache(model, edge_idx, edge_type, cached_emb, device, n_samples=10, tol=1e-6)
    print(f"Cache verification: {'PASS' if cache_ok else 'FAIL'} (max_diff={max_diff:.2e})")

    # Step 3: Evaluate
    print("\n=== Evaluating on Test Set ===")
    t0 = time.time()

    if cache_ok:
        print("Using cached embeddings (O(1) lookup per triple)")
        mrr, h1, h3, h10 = evaluate_cached(model, test, n_ent, cached_emb, device)
    else:
        print("Cache verification failed, falling back to batch evaluation")
        mrr, h1, h3, h10 = evaluate_batch_fallback(model, test, n_ent, edge_idx, edge_type, device)

    eval_time = time.time() - t0

    result = f"""R-GCN Evaluation Results (Cached Embeddings):
- MRR: {mrr:.4f}
- Hits@1: {h1:.4f}
- Hits@3: {h3:.4f}
- Hits@10: {h10:.4f}
- Cache verification: {'PASS' if cache_ok else 'FAIL'} (max_diff={max_diff:.2e})
- Evaluation time: {eval_time:.1f}s for {len(test)} triples
- Entities: {n_ent}, Relations: {n_rel}"""

    print(result)

    with open('/root/autodl-tmp/graphrag2/ctwd_kge/results_ctwd_rgcn.txt', 'w') as f:
        f.write(result)

    print(f"\nResults written to /root/autodl-tmp/graphrag2/ctwd_kge/results_ctwd_rgcn.txt")

if __name__ == '__main__':
    main()