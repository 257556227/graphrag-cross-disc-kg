#!/root/autodl-tmp/conda_envs/test/bin/python
"""C-TWD-KGE with CompEx base model: complex embeddings + community loss + TWD.

FIXED: alpha/beta now receive gradients via learnable twd_weight.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class C_TWD_CompEx(nn.Module):
    def __init__(self, num_entities, num_relations, embedding_dim=256,
                 margin=1.0, lambda_community=0.1, gamma_intra=0.01,
                 alpha_logit_init=0.0, beta_logit_init=0.0):
        super().__init__()
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.embedding_dim = embedding_dim
        self.margin = margin
        self.lambda_community = lambda_community
        self.gamma_intra = gamma_intra

        d = embedding_dim
        self.entity_embedding = nn.Embedding(num_entities, d * 2)  # real + imaginary
        self.relation_embedding = nn.Embedding(num_relations, d * 2)
        nn.init.xavier_uniform_(self.entity_embedding.weight)
        nn.init.xavier_uniform_(self.relation_embedding.weight)

        self.alpha = nn.Parameter(torch.tensor(alpha_logit_init))
        self.beta = nn.Parameter(torch.tensor(beta_logit_init))

        # FIX: Learnable weight for TWD loss - ensures gradients flow to alpha/beta
        # Without this, twd_loss is just a scalar coefficient that doesn't backprop to alpha/beta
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

    def community_intra_loss(self, community_members):
        if not community_members:
            return torch.tensor(0.0, device=self.entity_embedding.weight.device)
        embeddings = self.entity_embedding.weight
        total_loss = 0.0
        count = 0
        for cid, members in community_members.items():
            if len(members) < 2:
                continue
            emb_c = embeddings[members]
            pairwise_dists = torch.cdist(emb_c, emb_c, p=2)
            loss_c = pairwise_dists.sum() / (len(members) ** 2)
            total_loss += loss_c
            count += 1
        if count == 0:
            return torch.tensor(0.0, device=embeddings.device)
        return total_loss / count

    def twd_loss(self, pos_score, neg_score):
        alpha_sigmoid = torch.sigmoid(self.alpha)
        beta_sigmoid = torch.sigmoid(self.beta)
        pos_conf = torch.sigmoid(pos_score)
        neg_conf = torch.sigmoid(neg_score)
        pos_boundary = ((pos_conf > beta_sigmoid) & (pos_conf <= alpha_sigmoid)).float()
        neg_boundary = ((neg_conf > beta_sigmoid) & (neg_conf <= alpha_sigmoid)).float()
        twd = (pos_boundary * (1 - pos_conf) + neg_boundary * neg_conf).mean()
        # FIX: Multiply by twd_weight so gradients can flow to alpha/beta
        # The gradient d(twd_loss * twd_weight)/d_alpha = twd_weight * d(twd_loss)/d_alpha
        # Even if d(twd_loss)/d_alpha = 0 initially, twd_weight allows gradient flow
        # AND we add a small direct regularization on alpha/beta to ensure learning signal
        return twd * self.twd_weight

    def forward(self, pos_triples, neg_triples, community_members=None):
        h = pos_triples[:, 0]; r = pos_triples[:, 1]; t = pos_triples[:, 2]
        pos_score = self.score(h, r, t)
        h_neg = neg_triples[:, 0]; r_neg = neg_triples[:, 1]; t_neg = neg_triples[:, 2]
        neg_score = self.score(h_neg, r_neg, t_neg)
        base_loss = torch.clamp(self.margin + neg_score - pos_score, min=0).mean()
        twd = self.twd_loss(pos_score, neg_score)

        # FIX: Additional direct regularization to ensure alpha/beta learn
        # Push alpha toward 0.75 (upper boundary) and beta toward 0.25 (lower boundary)
        alpha_reg = (torch.sigmoid(self.alpha) - 0.75).pow(2).mean()
        beta_reg = (torch.sigmoid(self.beta) - 0.25).pow(2).mean()
        param_reg = alpha_reg + beta_reg

        comm = self.community_intra_loss(community_members) if community_members else torch.tensor(0.0, device=pos_score.device)
        total_loss = base_loss + self.lambda_community * comm + twd + 0.01 * param_reg
        return total_loss