#!/usr/bin/env python
"""Evaluate C-TWD-CompEx on FULL 3134 test set to confirm results."""
import sys, torch, time, json
sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')
from models.ctwd_compex_fixed import C_TWD_CompEx
from data.loaders import create_dataloaders
from evaluation.evaluate import evaluate_filtered

device = torch.device('cuda')
_, _, test_loader = create_dataloaders('/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
test_dataset = test_loader.dataset

def eval_checkpoint(name, path, **kw):
    print(f"\n=== {name} ===")
    ckpt = torch.load(path, map_location=device)
    model = C_TWD_CompEx(**kw).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"  Checkpoint: alpha={ckpt.get('alpha', '?')}, beta={ckpt.get('beta', '?')}, val_loss={ckpt.get('val_loss', '?')}")
    print(f"  Entity embedding: {model.state_dict()['entity_embedding.weight'].shape}")

    t1 = time.time()
    mrr, h1, h3, h10 = evaluate_filtered(model, test_dataset.test_triples,
                                          test_dataset.all_triples_set, test_dataset.num_entities)
    elapsed = time.time() - t1
    print(f"  FULL TEST MRR: {mrr:.4f}, H1: {h1:.4f}, H3: {h3:.4f}, H10: {h10:.4f} ({elapsed:.0f}s)")

    result = {'name': name, 'MRR': float(mrr), 'Hits1': float(h1), 'Hits3': float(h3),
              'Hits10': float(h10), 'eval_time_s': elapsed}
    with open(f'/root/autodl-tmp/graphrag2/ctwd_kge/logs/{name}_full3134.json', 'w') as f:
        json.dump(result, f, indent=2)
    return mrr

# Evaluate C-TWD-CompEx on full test
eval_checkpoint('C-TWD-CompEx-l005', '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_compex_l005_20260510_020656.pt',
                 num_entities=test_dataset.num_entities, num_relations=test_dataset.num_relations,
                 embedding_dim=256, margin=1.0, lambda_community=0.05,
                 alpha_logit_init=-2.0, beta_logit_init=-2.0)

eval_checkpoint('C-TWD-CompEx-fixed', '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_compex_fixed_20260510_023906.pt',
                 num_entities=test_dataset.num_entities, num_relations=test_dataset.num_relations,
                 embedding_dim=256, margin=1.0, lambda_community=0.05,
                 alpha_logit_init=-2.0, beta_logit_init=-2.0)

eval_checkpoint('C-TWD-CompEx-l02', '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_compex_l02_20260510_030220.pt',
                 num_entities=test_dataset.num_entities, num_relations=test_dataset.num_relations,
                 embedding_dim=256, margin=1.0, lambda_community=0.2,
                 alpha_logit_init=-2.0, beta_logit_init=-2.0)

# Also vanilla CompEx full test
from models.compex import CompEx as VanillaCompEx
print("\n=== CompEx-vanilla (full test) ===")
ckpt = torch.load('/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/vanilla_compex_20260510_014646.pt', map_location=device)
model = VanillaCompEx(num_entities=test_dataset.num_entities, num_relations=test_dataset.num_relations,
                      embedding_dim=256, margin=1.0).to(device)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
t1 = time.time()
mrr, h1, h3, h10 = evaluate_filtered(model, test_dataset.test_triples,
                                       test_dataset.all_triples_set, test_dataset.num_entities)
print(f"  FULL TEST MRR: {mrr:.4f}, H1: {h1:.4f}, H3: {h3:.4f}, H10: {h10:.4f} ({time.time()-t1:.0f}s)")

with open('/root/autodl-tmp/graphrag2/ctwd_kge/logs/CompEx-vanilla_full3134.json', 'w') as f:
    json.dump({'name': 'CompEx-vanilla', 'MRR': float(mrr), 'Hits1': float(h1),
               'Hits3': float(h3), 'Hits10': float(h10)}, f)

print("\nAll full evaluations complete")