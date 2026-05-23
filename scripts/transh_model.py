#!/usr/bin/env python3
"""
TransH Model: Knowledge Graph Embedding by Translation on Hyperplanes.
Standalone implementation for remote training on WN18RR.

TransH (Wang et al., 2014):
- Each relation r has a normal vector w_r and a translation vector d_r
- Entity h is projected onto r's hyperplane: h' = h - (w_r · h) * w_r
- Entity t is projected onto r's hyperplane: t' = t - (w_r · t) * w_r
- Score: ||h' + d_r - t'||_2

Usage:
    python transh_model.py [--epochs 15] [--dim 256] [--lr 0.001]
"""
import os
import sys
import json
import time
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TransH(nn.Module):
    """TransH: Knowledge Graph Embedding by Translation on Hyperplanes."""

    def __init__(self, num_entities, num_relations, embedding_dim, margin=1.0):
        super().__init__()
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.embedding_dim = embedding_dim
        self.margin = margin

        # Entity embeddings
        self.entity_embedding = nn.Embedding(num_entities, embedding_dim)
        # Relation translation vectors
        self.relation_embedding = nn.Embedding(num_relations, embedding_dim)
        # Relation normal vectors (for hyperplane)
        self.relation_normal = nn.Embedding(num_relations, embedding_dim)

        # Xavier initialization
        nn.init.xavier_uniform_(self.entity_embedding.weight)
        nn.init.xavier_uniform_(self.relation_embedding.weight)
        nn.init.xavier_uniform_(self.relation_normal.weight)

    def project_to_hyperplane(self, emb, normal):
        """Project entity embedding onto relation-specific hyperplane.
        h' = h - (w_r · h) * w_r
        """
        # Normalize the normal vector
        normal = F.normalize(normal, p=2, dim=-1)
        # Project: emb_proj = emb - (normal · emb) * normal
        dot_product = (emb * normal).sum(dim=-1, keepdim=True)  # [batch, 1]
        emb_proj = emb - dot_product * normal
        return emb_proj

    def score(self, h, r, t):
        """Compute TransH score for triples.
        Score = -||h' + d_r - t'||_2
        """
        h_emb = self.entity_embedding(h)
        r_emb = self.relation_embedding(r)
        t_emb = self.entity_embedding(t)
        r_normal = self.relation_normal(r)

        # L2 normalize entity embeddings
        h_emb = F.normalize(h_emb, p=2, dim=-1)
        t_emb = F.normalize(t_emb, p=2, dim=-1)

        # Project onto hyperplane
        h_proj = self.project_to_hyperplane(h_emb, r_normal)
        t_proj = self.project_to_hyperplane(t_emb, r_normal)

        # TransH score: ||h' + d_r - t'||_2
        score = torch.norm(h_proj + r_emb - t_proj, p=2, dim=-1)
        return -score  # Negative because lower distance = better

    def forward(self, pos_triples, neg_triples):
        """Margin ranking loss."""
        h_pos, r_pos, t_pos = pos_triples[:, 0], pos_triples[:, 1], pos_triples[:, 2]
        h_neg, r_neg, t_neg = neg_triples[:, 0], neg_triples[:, 1], neg_triples[:, 2]

        pos_score = self.score(h_pos, r_pos, t_pos)
        neg_score = self.score(h_neg, r_neg, t_neg)

        # Margin ranking loss
        loss = torch.clamp(self.margin + neg_score - pos_score, min=0)
        return loss.mean()

    def predict_all_tails(self, h, r, all_entity_ids):
        """Predict scores for all possible tail entities."""
        h_emb = self.entity_embedding(h)  # [1, dim]
        r_emb = self.relation_embedding(r)  # [1, dim]
        r_normal = self.relation_normal(r)  # [1, dim]

        h_emb = F.normalize(h_emb, p=2, dim=-1)
        h_proj = self.project_to_hyperplane(h_emb, r_normal)  # [1, dim]

        # Project all entities
        all_emb = self.entity_embedding(all_entity_ids)  # [N, dim]
        all_emb = F.normalize(all_emb, p=2, dim=-1)
        # Expand r_normal to match all_emb: [1, dim] -> [N, dim]
        all_normal = r_normal.expand(all_emb.size(0), -1)
        all_proj = self.project_to_hyperplane(all_emb, all_normal)  # [N, dim]

        # Compute scores: h' + d_r - t'
        h_r = h_proj + r_emb  # [1, dim]
        scores = -torch.norm(all_proj - h_r, p=2, dim=-1)  # [N]
        return scores


def load_triples(path):
    """Load triples from file (h\trelation\tt format)."""
    triples = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) == 3:
                triples.append((parts[0], parts[1], parts[2]))
    return triples


def build_mappings(train_triples):
    """Build entity and relation to ID mappings."""
    entities = set()
    relations = set()
    for h, r, t in train_triples:
        entities.add(h)
        entities.add(t)
        relations.add(r)

    entity2id = {e: i for i, e in enumerate(sorted(entities))}
    relation2id = {r: i for i, r in enumerate(sorted(relations))}
    return entity2id, relation2id


def triples_to_ids(triples, entity2id, relation2id):
    """Convert string triples to ID triples."""
    ids = []
    for h, r, t in triples:
        if h in entity2id and t in entity2id and r in relation2id:
            ids.append((entity2id[h], relation2id[r], entity2id[t]))
    return ids


def negative_sampling(pos_triple, num_entities, all_triples_set):
    """Generate a negative sample by corrupting head or tail."""
    h, r, t = pos_triple
    for _ in range(50):  # Max attempts
        if random.random() < 0.5:
            # Corrupt head
            h_neg = random.randint(0, num_entities - 1)
            if (h_neg, r, t) not in all_triples_set:
                return (h_neg, r, t)
        else:
            # Corrupt tail
            t_neg = random.randint(0, num_entities - 1)
            if (h, r, t_neg) not in all_triples_set:
                return (h, r, t_neg)
    # Fallback
    return (random.randint(0, num_entities - 1), r, random.randint(0, num_entities - 1))


def evaluate_filtered(model, test_triples, all_triples_set, entity2id, device, batch_size=256):
    """Evaluate with filtered ranking protocol."""
    model.eval()
    num_entities = len(entity2id)
    all_entity_ids = torch.arange(num_entities, device=device)

    ranks = []
    reciprocal_ranks = []

    with torch.no_grad():
        for i in range(0, len(test_triples), batch_size):
            batch = test_triples[i:i+batch_size]
            for h, r, t in batch:
                # Get scores for all tails
                scores = model.predict_all_tails(
                    torch.tensor([h], device=device),
                    torch.tensor([r], device=device),
                    all_entity_ids
                )
                scores = scores.cpu().numpy()

                # Filter: remove known true triples (except the test triple)
                for h2, r2, t2 in all_triples_set:
                    if h2 == h and r2 == r and t2 != t:
                        scores[t2] = float('-inf')

                # Compute rank
                true_score = scores[t]
                rank = (scores >= true_score).sum()
                ranks.append(rank)
                reciprocal_ranks.append(1.0 / rank)

    mrr = np.mean(reciprocal_ranks)
    hits1 = np.mean([r <= 1 for r in ranks])
    hits3 = np.mean([r <= 3 for r in ranks])
    hits10 = np.mean([r <= 10 for r in ranks])

    return {
        'MRR': round(mrr, 4),
        'Hits@1': round(hits1, 4),
        'Hits@3': round(hits3, 4),
        'Hits@10': round(hits10, 4),
        'num_test': len(test_triples)
    }


def main():
    parser = argparse.ArgumentParser(description='TransH Training on WN18RR')
    parser.add_argument('--data-dir', default='data/WN18RR', help='Data directory')
    parser.add_argument('--epochs', type=int, default=15, help='Number of epochs')
    parser.add_argument('--dim', type=int, default=256, help='Embedding dimension')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--margin', type=float, default=1.0, help='Margin for ranking loss')
    parser.add_argument('--batch-size', type=int, default=512, help='Batch size')
    parser.add_argument('--neg-per-pos', type=int, default=1, help='Negative samples per positive')
    parser.add_argument('--eval-every', type=int, default=5, help='Evaluate every N epochs')
    parser.add_argument('--model-dir', default='checkpoint/transh', help='Model save directory')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load data
    print("Loading data...")
    train_triples = load_triples(os.path.join(args.data_dir, 'train.txt'))
    valid_triples = load_triples(os.path.join(args.data_dir, 'valid.txt'))
    test_triples = load_triples(os.path.join(args.data_dir, 'test.txt'))
    print(f"Train: {len(train_triples)}, Valid: {len(valid_triples)}, Test: {len(test_triples)}")

    # Build mappings
    entity2id, relation2id = build_mappings(train_triples + valid_triples + test_triples)
    num_entities = len(entity2id)
    num_relations = len(relation2id)
    print(f"Entities: {num_entities}, Relations: {num_relations}")

    # Convert to IDs
    train_ids = triples_to_ids(train_triples, entity2id, relation2id)
    valid_ids = triples_to_ids(valid_triples, entity2id, relation2id)
    test_ids = triples_to_ids(test_triples, entity2id, relation2id)

    # Build set for negative sampling
    all_triples_set = set(train_ids + valid_ids + test_ids)

    # Create model
    model = TransH(num_entities, num_relations, args.dim, args.margin).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # Training
    os.makedirs(args.model_dir, exist_ok=True)
    best_mrr = 0.0

    print(f"\nTraining TransH for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        model.train()
        random.shuffle(train_ids)

        total_loss = 0.0
        num_batches = 0

        for i in range(0, len(train_ids), args.batch_size):
            batch = train_ids[i:i+args.batch_size]
            if len(batch) == 0:
                continue

            # Generate negative samples
            neg_batch = []
            for h, r, t in batch:
                for _ in range(args.neg_per_pos):
                    neg_batch.append(negative_sampling((h, r, t), num_entities, all_triples_set))

            pos_tensor = torch.tensor(batch, dtype=torch.long, device=device)
            neg_tensor = torch.tensor(neg_batch, dtype=torch.long, device=device)

            # Repeat pos for neg_per_pos
            if args.neg_per_pos > 1:
                pos_tensor = pos_tensor.repeat_interleave(args.neg_per_pos, dim=0)

            loss = model(pos_tensor, neg_tensor)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        print(f"Epoch {epoch+1}/{args.epochs} | Loss: {avg_loss:.4f}", end='')

        # Evaluate
        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            metrics = evaluate_filtered(model, test_ids, all_triples_set, entity2id, device)
            print(f" | MRR: {metrics['MRR']:.4f} | Hits@1: {metrics['Hits@1']:.4f} | Hits@3: {metrics['Hits@3']:.4f} | Hits@10: {metrics['Hits@10']:.4f}")

            if metrics['MRR'] > best_mrr:
                best_mrr = metrics['MRR']
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'metrics': metrics,
                    'args': vars(args),
                }, os.path.join(args.model_dir, 'best_model.pt'))
                print(f"  -> New best MRR: {best_mrr:.4f}")
        else:
            print()

    # Final evaluation
    print("\n=== Final Evaluation ===")
    checkpoint = torch.load(os.path.join(args.model_dir, 'best_model.pt'), weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    final_metrics = evaluate_filtered(model, test_ids, all_triples_set, entity2id, device)
    print(f"MRR: {final_metrics['MRR']:.4f}")
    print(f"Hits@1: {final_metrics['Hits@1']:.4f}")
    print(f"Hits@3: {final_metrics['Hits@3']:.4f}")
    print(f"Hits@10: {final_metrics['Hits@10']:.4f}")

    # Save results
    results_path = os.path.join(args.model_dir, 'results.json')
    with open(results_path, 'w') as f:
        json.dump({
            'model': 'TransH',
            'best_mrr': best_mrr,
            'final_metrics': final_metrics,
            'args': vars(args),
        }, f, indent=2)
    print(f"\nResults saved to {results_path}")


if __name__ == '__main__':
    main()
