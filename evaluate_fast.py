"""Optimized filtered ranking evaluation using batch matrix operations."""
import torch
import numpy as np


def evaluate_filtered_fast(model, test_triples, all_triples_set, num_entities, batch_size=32, entity_chunk=5000, k=40):
    """
    Highly optimized filtered ranking evaluation using chunked batch matrix operations.

    Args:
        model: KGE model with entity_embedding and relation_embedding
        test_triples: List of (h, r, t) tuples
        all_triples_set: Set of all valid (h, r, t) triples for filtering
        num_entities: Total number of entities
        batch_size: Number of test triples to process in parallel per chunk
        entity_chunk: Number of entities to score at once (controls memory)
        k: Top-k candidates to retrieve per triple (should be >= hits@k)

    Returns:
        MRR, Hits@1, Hits@3, Hits@10
    """
    model.eval()
    device = model.entity_embedding.weight.device

    # Convert test_triples to tensor
    test_triples_tensor = torch.tensor(test_triples, dtype=torch.long).to(device)
    h_test = test_triples_tensor[:, 0]
    r_test = test_triples_tensor[:, 1]
    t_test = test_triples_tensor[:, 2]

    # Build filtered set for each (h,r) pair
    all_triples_list = list(all_triples_set)
    hr_filter = {}
    for h, r, t in all_triples_list:
        hr_filter.setdefault((h, r), set()).add(t)

    # Pre-fetch entity embeddings: shape (num_entities, embedding_dim)
    entity_embs = model.entity_embedding.weight  # (num_entities, embedding_dim)
    num_test = len(test_triples)
    ranks = []

    with torch.no_grad():
        for start in range(0, num_test, batch_size):
            end = min(start + batch_size, num_test)
            current_batch = end - start

            if start % 500 == 0:
                print(f"  Processing {start}/{num_test}", flush=True)

            # Get embeddings for this batch of test triples
            h_embs = model.entity_embedding(h_test[start:end])  # (batch, dim)
            r_embs = model.relation_embedding(r_test[start:end])  # (batch, dim)
            t_true = t_test[start:end]  # (batch,)

            # Process entities in chunks to avoid OOM
            all_scores_chunks = []
            for ent_start in range(0, num_entities, entity_chunk):
                ent_end = min(ent_start + entity_chunk, num_entities)
                ent_count = ent_end - ent_start

                # Get entity embeddings for this chunk
                entity_chunk_embs = entity_embs[ent_start:ent_end]  # (chunk, dim)

                # Compute scores: h + r - t for each (h,r) and each t in chunk
                # h_embs: (batch, dim), entity_chunk: (chunk, dim)
                # Result: (batch, chunk)
                h_exp = h_embs.unsqueeze(1).expand(-1, ent_count, -1)  # (batch, chunk, dim)
                r_exp = r_embs.unsqueeze(1).expand(-1, ent_count, -1)  # (batch, chunk, dim)
                t_exp = entity_chunk_embs.unsqueeze(0).expand(current_batch, -1, -1)  # (batch, chunk, dim)

                diff = h_exp + r_exp - t_exp
                chunk_scores = torch.norm(diff, p=2, dim=2)  # (batch, chunk)
                all_scores_chunks.append(chunk_scores)

            # Concatenate all chunks: (batch, num_entities)
            all_scores = torch.cat(all_scores_chunks, dim=1)
            all_scores = -all_scores  # Negate for ranking

            # Get top-k candidates for each test triple
            top_k_scores, top_k_indices = torch.topk(all_scores, k=k, dim=1)

            # For each triple, find the rank of the true tail
            for i in range(current_batch):
                true_t = t_true[i].item()
                h_i = h_test[start + i].item()
                r_i = r_test[start + i].item()
                filtered_tails = hr_filter.get((h_i, r_i), set())
                true_score = all_scores[i, true_t].item()

                # Count rank among non-filtered entities
                rank = 1
                candidates = top_k_indices[i]
                candidate_scores = top_k_scores[i]

                for j, e in enumerate(candidates.tolist()):
                    if e == true_t:
                        ranks.append(rank)
                        break
                    if e in filtered_tails:
                        continue
                    s = candidate_scores[j].item()
                    if s > true_score:
                        rank += 1
                    elif s == true_score and e < true_t:
                        rank += 1
                else:
                    # True entity not in top-k, search remaining
                    remaining_scores = all_scores[i]
                    sorted_indices = torch.argsort(remaining_scores, descending=True)
                    for e in sorted_indices.tolist():
                        if e == true_t:
                            ranks.append(rank)
                            break
                        if e in filtered_tails:
                            continue
                        rank += 1

    reciprocal_ranks = [1.0 / r for r in ranks]
    mrr = np.mean(reciprocal_ranks)
    hits_1 = np.mean([1 if r <= 1 else 0 for r in ranks])
    hits_3 = np.mean([1 if r <= 3 else 0 for r in ranks])
    hits_10 = np.mean([1 if r <= 10 else 0 for r in ranks])

    return mrr, hits_1, hits_3, hits_10
