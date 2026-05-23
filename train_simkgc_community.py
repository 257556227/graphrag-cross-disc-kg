#!/usr/bin/env python
"""
SimKGC with Community-Aware Negative Sampling for WN18RR.
Based on bert_kge_bge_v2.py with community-aware negative sampling:
- 50% negative samples from same community as positive tail
- 50% random corruption
- Only modify negative sampling logic, don't change BERT encoder
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import json
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from tqdm import tqdm
from collections import defaultdict

# Set seeds
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# ============= Data Loading =============
def load_wn18rr(data_dir):
    """Load WN18RR dataset from SimKGC data format."""
    with open(os.path.join(data_dir, 'train.txt'), 'r') as f:
        train_triples = [line.strip().split('\t') for line in f]
    with open(os.path.join(data_dir, 'valid.txt'), 'r') as f:
        valid_triples = [line.strip().split('\t') for line in f]
    with open(os.path.join(data_dir, 'test.txt'), 'r') as f:
        test_triples = [line.strip().split('\t') for line in f]

    entities = set()
    relations = set()
    for triples in [train_triples, valid_triples, test_triples]:
        for h, r, t in triples:
            entities.add(h)
            entities.add(t)
            relations.add(r)

    entity_to_id = {e: i for i, e in enumerate(sorted(entities))}
    relation_to_id = {r: i for i, r in enumerate(sorted(relations))}

    train_data = [(entity_to_id[h], relation_to_id[r], entity_to_id[t]) for h, r, t in train_triples]
    valid_data = [(entity_to_id[h], relation_to_id[r], entity_to_id[t]) for h, r, t in valid_triples]
    test_data = [(entity_to_id[h], relation_to_id[r], entity_to_id[t]) for h, r, t in test_triples]

    return train_data, valid_data, test_data, entity_to_id, relation_to_id

# ============= Community Detection =============
def build_entity_graph(triples, num_entities):
    """Build adjacency list for community detection via connected components."""
    adj = defaultdict(set)
    for h, r, t in triples:
        adj[h].add(t)
        adj[t].add(h)  # Undirected graph for connectivity
    return adj

def find_connected_components(adj, num_entities):
    """Find connected components using BFS."""
    visited = [False] * num_entities
    entity_community = [-1] * num_entities
    communities = defaultdict(list)

    for start in range(num_entities):
        if visited[start]:
            continue
        # BFS to find all nodes in this component
        queue = [start]
        cid = len(communities)
        visited[start] = True
        entity_community[start] = cid

        while queue:
            node = queue.pop(0)
            communities[cid].append(node)
            for neighbor in adj[node]:
                if not visited[neighbor]:
                    visited[neighbor] = True
                    entity_community[neighbor] = cid
                    queue.append(neighbor)

    # Convert to proper format
    community_members = {cid: members for cid, members in communities.items()}
    return community_members, entity_community

# ============= BERT Encoder =============
from transformers import BertModel, BertTokenizer

class BERTKGEModel(nn.Module):
    def __init__(self, num_entities, num_relations, bert_model_path, embedding_dim=1024):
        super().__init__()
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.embedding_dim = embedding_dim

        print(f"Loading BERT model from {bert_model_path}...")
        self.bert = BertModel.from_pretrained(bert_model_path)
        self.tokenizer = BertTokenizer.from_pretrained(bert_model_path)

        self.entity_embedding = nn.Embedding(num_entities, embedding_dim)
        self.relation_embedding = nn.Embedding(num_relations, embedding_dim)

        for param in self.bert.parameters():
            param.requires_grad = False

    def encode_text(self, text):
        inputs = self.tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=32)
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        outputs = self.bert(**inputs)
        return outputs.last_hidden_state[:, 0, :]

    def initialize_embeddings(self, entity_names, relation_names):
        print("Initializing entity embeddings with BERT...")
        all_embs = []
        for name in tqdm(entity_names, desc="Encoding entities"):
            emb = self.encode_text(name)
            all_embs.append(emb)
        entity_embs = torch.cat(all_embs, dim=0).detach().cpu()

        rel_embs = []
        for name in tqdm(relation_names, desc="Encoding relations"):
            emb = self.encode_text(name)
            rel_embs.append(emb)
        relation_embs = torch.cat(rel_embs, dim=0).detach().cpu()

        self.entity_embedding.weight.data = entity_embs.to(DEVICE)
        self.relation_embedding.weight.data = relation_embs.to(DEVICE)

        for param in self.bert.parameters():
            param.requires_grad = True

    def score(self, h_idx, r_idx, t_idx):
        h_emb = self.entity_embedding(h_idx)
        r_emb = self.relation_embedding(r_idx)
        t_emb = self.entity_embedding(t_idx)
        pred_t = h_emb + r_emb
        score = -torch.norm(pred_t - t_emb, p=2, dim=-1)
        return score

# ============= Dataset =============
class KGEDataset(Dataset):
    def __init__(self, triples):
        self.triples = triples

    def __len__(self):
        return len(self.triples)

    def __getitem__(self, idx):
        return torch.tensor(self.triples[idx])

def collate_fn(batch):
    return torch.stack(batch)

# ============= Community-Aware Negative Sampling =============
def generate_community_negatives(pos_triples, num_entities, all_triples_set,
                                  community_members, entity_community,
                                  all_pos_relations, community_ratio=0.5):
    """Generate community-aware negative samples.

    For each positive triple (h,r,t):
    - 50% chance: corrupt t by sampling from t's community
    - 50% chance: traditional random corruption
    - Always exclude known positive pairs (h,r,*) to avoid false negatives
    """
    neg_triples = []
    batch_size = len(pos_triples)

    # Build community entity lists for fast lookup
    community_entity_lists = {}
    for cid, members in community_members.items():
        community_entity_lists[cid] = list(members)

    for i in range(batch_size):
        h, r, t = pos_triples[i]
        use_community = random.random() < community_ratio

        if use_community and entity_community[t] >= 0:
            cid = entity_community[t]
            community_entities = community_entity_lists.get(cid, [])
            if len(community_entities) > 1:
                # Sample from t's community (excluding t itself)
                candidates = [e for e in community_entities if e != t]
                if candidates:
                    # Exclude known positive tails for (h,r)
                    if all_pos_relations is not None and (h, r) in all_pos_relations:
                        known_tails = all_pos_relations[(h, r)]
                        candidates = [e for e in candidates if e not in known_tails]
                    if candidates:
                        new_t = random.choice(candidates)
                        neg_triples.append((h, r, new_t))
                        continue

        # Fallback to random corruption
        while True:
            new_t = random.randint(0, num_entities - 1)
            # Exclude known positive tails for (h,r)
            if all_pos_relations is not None and (h, r) in all_pos_relations:
                if new_t not in all_pos_relations[(h, r)]:
                    neg_triples.append((h, r, new_t))
                    break
            elif new_t != t:
                neg_triples.append((h, r, new_t))
                break

    return torch.tensor(neg_triples)

# ============= Memory-Efficient Evaluation =============
def evaluate(model, test_triples, all_triples_set, num_entities, batch_size=32):
    """Evaluate using MRR and Hits@k with batched evaluation to save memory."""
    model.eval()
    ranks = []

    print(f"Evaluating on {len(test_triples)} test triples...")
    for i in tqdm(range(len(test_triples)), desc="Evaluating triples"):
        h, r, t = test_triples[i]
        h_tensor = torch.tensor([h]).to(DEVICE)
        r_tensor = torch.tensor([r]).to(DEVICE)
        t_tensor = torch.tensor([t]).to(DEVICE)

        # Get score for true tail
        true_score = model.score(h_tensor, r_tensor, t_tensor).item()

        # Get scores for all candidate tails in batches
        all_scores = []
        for batch_start in range(0, num_entities, batch_size):
            batch_end = min(batch_start + batch_size, num_entities)
            t_batch = torch.arange(batch_start, batch_end).to(DEVICE)
            scores = model.score(h_tensor.expand(len(t_batch)), r_tensor.expand(len(t_batch)), t_batch)
            all_scores.append(scores.cpu())
        all_scores = torch.cat(all_scores, dim=0)

        # Count how many have higher score than true
        rank = (all_scores > true_score).sum().item() + 1
        ranks.append(rank)

    mrr = np.mean([1.0 / r for r in ranks])
    hits1 = np.mean([1.0 if r <= 1 else 0.0 for r in ranks])
    hits10 = np.mean([1.0 if r <= 10 else 0.0 for r in ranks])

    return {'MRR': mrr, 'Hits@1': hits1, 'Hits@10': hits10}

# ============= Main Training =============
def main():
    DATA_DIR = '/root/autodl-tmp/graphrag2/third_party/SimKGC/data/WN18RR'
    OUTPUT_DIR = '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/simkgc_community'
    BERT_MODEL_PATH = '/root/autodl-tmp/BAAI/bge-large-zh-v1___5'
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("SimKGC with Community-Aware Negative Sampling")
    print("=" * 60)

    print("\nLoading data...")
    train_data, valid_data, test_data, entity_to_id, relation_to_id = load_wn18rr(DATA_DIR)
    print(f"Entities: {len(entity_to_id)}, Relations: {len(relation_to_id)}")
    print(f"Train: {len(train_data)}, Valid: {len(valid_data)}, Test: {len(test_data)}")

    id_to_entity = {v: k for k, v in entity_to_id.items()}
    id_to_relation = {v: k for k, v in relation_to_id.items()}

    # Build community structure from training graph
    print("\nBuilding community structure via connected components...")
    adj = build_entity_graph(train_data, len(entity_to_id))
    community_members, entity_community = find_connected_components(adj, len(entity_to_id))
    num_communities = len(community_members)
    print(f"Found {num_communities} communities")
    community_sizes = [len(members) for members in community_members.values()]
    print(f"Community size stats: min={min(community_sizes)}, max={max(community_sizes)}, avg={np.mean(community_sizes):.1f}")

    # Build all_pos_relations for false negative avoidance
    print("Building positive relation lookup...")
    all_pos_relations = defaultdict(set)
    for h, r, t in train_data + valid_data + test_data:
        all_pos_relations[(h, r)].add(t)

    all_triples_set = set(train_data + valid_data + test_data)

    print("\nCreating BERT-based model...")
    model = BERTKGEModel(
        num_entities=len(entity_to_id),
        num_relations=len(relation_to_id),
        bert_model_path=BERT_MODEL_PATH,
        embedding_dim=1024
    ).to(DEVICE)

    entity_names = [id_to_entity[i] for i in range(len(entity_to_id))]
    relation_names = [id_to_relation[i] for i in range(len(relation_to_id))]
    model.initialize_embeddings(entity_names, relation_names)

    with open(os.path.join(OUTPUT_DIR, 'id_mappings.json'), 'w') as f:
        json.dump({
            'entity_to_id': entity_to_id,
            'relation_to_id': relation_to_id
        }, f)

    # Save community structure
    community_info = {
        'num_communities': num_communities,
        'community_sizes': community_sizes,
        'entity_community': entity_community
    }
    with open(os.path.join(OUTPUT_DIR, 'community_info.json'), 'w') as f:
        json.dump(community_info, f)

    EPOCHS = 15
    BATCH_SIZE = 128
    LR = 1e-4
    COMMUNITY_RATIO = 0.5

    optimizer = AdamW([
        {'params': model.bert.parameters(), 'lr': LR / 10},
        {'params': model.entity_embedding.parameters()},
        {'params': model.relation_embedding.parameters()},
    ], weight_decay=1e-4)

    train_dataset = KGEDataset(train_data)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

    results = []
    print("\n" + "=" * 60)
    print("Starting training with community-aware negative sampling")
    print(f"Community ratio: {COMMUNITY_RATIO} (50% same community, 50% random)")
    print("=" * 60)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

        for batch in pbar:
            pos_triples = batch.to(DEVICE).cpu().tolist()
            h = torch.tensor([p[0] for p in pos_triples]).to(DEVICE)
            r = torch.tensor([p[1] for p in pos_triples]).to(DEVICE)
            t = torch.tensor([p[2] for p in pos_triples]).to(DEVICE)

            # Community-aware negative sampling
            neg_triples = generate_community_negatives(
                pos_triples, len(entity_to_id), all_triples_set,
                community_members, entity_community, all_pos_relations,
                community_ratio=COMMUNITY_RATIO
            ).to(DEVICE)

            pos_scores = model.score(h, r, t)
            neg_h = neg_triples[:, 0]
            neg_r = neg_triples[:, 1]
            neg_t = neg_triples[:, 2]
            neg_scores = model.score(neg_h, neg_r, neg_t)

            loss = torch.clamp(-pos_scores + neg_scores + 1.0, min=0).mean()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1} - Average loss: {avg_loss:.4f}")

        if (epoch + 1) % 5 == 0:
            torch.cuda.empty_cache()
            metrics = evaluate(model, test_data, all_triples_set, len(entity_to_id), batch_size=256)
            print(f"Evaluation - MRR: {metrics['MRR']:.4f}, Hits@1: {metrics['Hits@1']:.4f}, Hits@10: {metrics['Hits@10']:.4f}")
            results.append({'epoch': epoch+1, 'loss': avg_loss, **metrics})

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, os.path.join(OUTPUT_DIR, f'checkpoint_epoch{epoch+1}.pt'))

    print("\n=== Final Evaluation ===")
    torch.cuda.empty_cache()
    final_metrics = evaluate(model, test_data, all_triples_set, len(entity_to_id), batch_size=256)
    print(f"Final MRR: {final_metrics['MRR']:.4f}")
    print(f"Final Hits@1: {final_metrics['Hits@1']:.4f}")
    print(f"Final Hits@10: {final_metrics['Hits@10']:.4f}")

    results.append({'epoch': 'final', **final_metrics})
    with open(os.path.join(OUTPUT_DIR, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    return final_metrics

if __name__ == '__main__':
    main()