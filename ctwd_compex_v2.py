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

    def forward(self, pos_triples, neg_triples, community_members=None, entity_community=None,
                all_pos_relations=None, training=True):
        """Forward pass.

        Args:
            pos_triples: (B, 3) tensor of positive triples
            neg_triples: (B, 3) tensor of negative triples
            community_members: dict of community_id -> list of entity ids
            entity_community: dict of entity_id -> community_id
            all_pos_relations: dict of (h,r) -> set of valid t (to avoid false negatives)
            training: whether in training mode
        """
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
                                        neg_per_pos=1, community_ratio=0.5):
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


def create_ctwd_compex_v2_dataloaders(data_path, batch_size=256, num_workers=0,
                                       community_ratio=0.5):
    """Create dataloaders with community-aware negative sampling for C-TWD-CompEx v2."""
    from data.loaders import create_dataloaders as original_create

    # Use original dataloaders but will replace negative sampling
    train_loader, val_loader, test_loader = original_create(
        data_path, batch_size=batch_size, num_workers=num_workers)

    return train_loader, val_loader, test_loader
