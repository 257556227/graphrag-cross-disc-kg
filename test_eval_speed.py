#!/usr/bin/env python
import torch
import time
import sys
sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')

from evaluation.evaluate import evaluate_filtered
from evaluation.evaluate_fast import evaluate_filtered_fast
from models.transe import TransE

num_entities = 40943
num_relations = 100
embedding_dim = 256

print('Creating TransE model with {} entities...'.format(num_entities))
model = TransE(num_entities, num_relations, embedding_dim)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

print('Creating test triples...')
test_triples = []
all_triples_set = set()
for i in range(3134):
    h = i % num_entities
    r = i % num_relations
    t = (i + 1) % num_entities
    test_triples.append((h, r, t))
    all_triples_set.add((h, r, t))

for i in range(500, 1000):
    h = i % num_entities
    r = i % num_relations
    t = (i + 7) % num_entities
    all_triples_set.add((h, r, t))

print('Test triples: {}, All triples: {}'.format(len(test_triples), len(all_triples_set)))
print('Device: {}'.format(device))

print('')
print('=== Testing original evaluate_filtered (500 triples only) ===')
start = time.time()
mrr, hits_1, hits_3, hits_10 = evaluate_filtered(model, test_triples[:500], all_triples_set, num_entities, batch_size=100)
orig_time_500 = time.time() - start
print('Original 500: {:.2f}s, MRR={:.4f}, Hits@1={:.4f}, Hits@3={:.4f}, Hits@10={:.4f}'.format(orig_time_500, mrr, hits_1, hits_3, hits_10))

print('')
print('=== Testing optimized evaluate_filtered_fast (3134 triples) ===')
start = time.time()
mrr2, hits_12, hits_32, hits_102 = evaluate_filtered_fast(model, test_triples, all_triples_set, num_entities, batch_size=32, entity_chunk=5000, k=40)
opt_time = time.time() - start
print('Optimized 3134: {:.2f}s, MRR={:.4f}, Hits@1={:.4f}, Hits@3={:.4f}, Hits@10={:.4f}'.format(opt_time, mrr2, hits_12, hits_32, hits_102))

print('')
print('=== Speed comparison ===')
print('Original 500 triples: {:.2f}s'.format(orig_time_500))
print('Optimized 3134 triples: {:.2f}s'.format(opt_time))
# Estimate time for 3134 with original
estimated_orig = orig_time_500 * (3134 / 500)
print('Estimated original 3134 triples: {:.2f}s'.format(estimated_orig))
print('Actual speedup: {:.2f}x'.format(estimated_orig / opt_time))
