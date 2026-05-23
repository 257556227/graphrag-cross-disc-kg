#!/root/autodl-tmp/conda_envs/test/bin/python
"""Test gradient flow in fixed C_TWD_CompEx model."""
import os, sys, torch, json
from collections import defaultdict

sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')
from models.ctwd_compex_fixed import C_TWD_CompEx  # Import the fixed model
from data.loaders import create_dataloaders

device = torch.device('cuda')
train_loader, val_loader, test_loader = create_dataloaders(
    '/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
train_dataset = train_loader.dataset

entity_rels = defaultdict(set)
for h, r, t in train_loader.dataset.triples:
    entity_rels[h].add(('out', r))
    entity_rels[t].add(('in', r))

entity_keys = {e: tuple(sorted(entity_rels.get(e, set()))) for e in range(train_dataset.num_entities)}
community_members = defaultdict(list)
for e, key in entity_keys.items():
    community_members[hash(key) % 500].append(e)
community_members = {k: v for k, v in community_members.items() if len(v) >= 5}

model = C_TWD_CompEx(
    num_entities=train_dataset.num_entities,
    num_relations=train_dataset.num_relations,
    embedding_dim=256,
    margin=1.0,
    lambda_community=0.1,
    gamma_intra=0.01,
    alpha_logit_init=0.0,
    beta_logit_init=-2.0
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

print(f"Initial alpha: {torch.sigmoid(model.alpha).item():.4f} (logit={model.alpha.item():.4f})")
print(f"Initial beta: {torch.sigmoid(model.beta).item():.4f} (logit={model.beta.item():.4f})")
print(f"Initial twd_weight: {model.twd_weight.item():.4f}")

model.train()
for batch in train_loader:
    pos_triples = batch['pos_triples'].to(device)
    neg_triples = batch['neg_triples'].to(device)

    optimizer.zero_grad()
    loss = model(pos_triples, neg_triples, community_members)
    print(f"\nTotal loss: {loss.item():.6f}")

    loss.backward()

    # Check ALL parameters with non-zero gradients
    print("\nParameters with non-zero gradients:")
    for name, param in model.named_parameters():
        if param.grad is not None:
            gnorm = param.grad.norm().item()
            if gnorm > 0:
                print(f"  {name}: grad_norm={gnorm:.6e}")

    # Check alpha, beta, twd_weight
    print(f"\nAlpha: value={model.alpha.item():.4f}, grad={model.alpha.grad}")
    print(f"Beta: value={model.beta.item():.4f}, grad={model.beta.grad}")
    print(f"TWD weight: value={model.twd_weight.item():.4f}, grad={model.twd_weight.grad}")

    optimizer.step()
    break

alpha_gnorm = model.alpha.grad.norm().item() if model.alpha.grad is not None else 0.0
beta_gnorm = model.beta.grad.norm().item() if model.beta.grad is not None else 0.0
twd_weight_gnorm = model.twd_weight.grad.norm().item() if model.twd_weight.grad is not None else 0.0

results = {
    "alpha_grad_norm": alpha_gnorm,
    "beta_grad_norm": beta_gnorm,
    "twd_weight_grad_norm": twd_weight_gnorm,
    "loss": loss.item(),
    "FIX_WORKS": alpha_gnorm > 1e-8 or beta_gnorm > 1e-8
}
print(f"\nResults: {results}")
print(f"\nFIX {'WORKS' if results['FIX_WORKS'] else 'FAILED'}: alpha/beta gradients = {alpha_gnorm:.2e}, {beta_gnorm:.2e}")

with open('/root/autodl-tmp/graphrag2/ctwd_kge/logs/gradient_diag_results.json', 'w') as f:
    json.dump(results, f, indent=2)