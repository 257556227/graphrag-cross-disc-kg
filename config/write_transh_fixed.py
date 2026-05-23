import paramiko
import json
from pathlib import Path
import time

CONFIG_FILE = Path(__file__).parent / "servers.json"

def load_config():
    with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
        return json.load(f)

def main():
    config = load_config()
    server = config.get("autodl-graphrag")
    host = server["host"]
    port = server["port"]
    user = server["user"]
    password = server["password"]
    remote_path = server["remote_path"]

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(host, port=port, username=user, password=password, timeout=20, banner_timeout=20)

    # Create a fixed version of the TransH script with CUDA_LAUNCH_BLOCKING and gradient clipping
    fix_script = '''#!/root/autodl-tmp/conda_envs/test/bin/python
"""TransH baseline on WN18RR - 15 epochs, with fixes."""
import os, sys, torch, json, time, logging
import numpy as np
from collections import defaultdict

sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')
from data.loaders import create_dataloaders
from evaluation.evaluate import evaluate_filtered

os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

ts = time.strftime('%Y%m%d_%H%M%S')
log_file = f'/root/autodl-tmp/graphrag2/logs/transh_baseline_{ts}.log'
os.makedirs('/root/autodl-tmp/graphrag2/logs', exist_ok=True)
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                    handlers=[logging.FileHandler(log_file), logging.StreamHandler()])
logger = logging.getLogger('transh')

device = torch.device('cuda')
logger.info("="*60)
logger.info("TransH Baseline - 15 epochs (dim=100) - Fixed")
logger.info("="*60)

train_loader, val_loader, test_loader = create_dataloaders(
    '/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
test_dataset = test_loader.dataset
logger.info(f"Entities: {test_dataset.num_entities}, Relations: {test_dataset.num_relations}")

class TransHModel(torch.nn.Module):
    def __init__(self, num_entities, num_relations, embedding_dim=100, margin=1.0, learning_rate=0.01):
        super().__init__()
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.embedding_dim = embedding_dim
        self.margin = margin
        self.lr = learning_rate

        # Entity embeddings
        self.entity_emb = torch.nn.Embedding(num_entities, embedding_dim)
        torch.nn.init.xavier_uniform_(self.entity_emb.weight)
        # Relation embeddings
        self.relation_emb = torch.nn.Embedding(num_relations, embedding_dim)
        torch.nn.init.xavier_uniform_(self.relation_emb.weight)
        # Normal vectors (hyperplane normals) - one per relation
        self.normal_vectors = torch.nn.Embedding(num_relations, embedding_dim)
        torch.nn.init.xavier_uniform_(self.normal_vectors.weight)

        # Normalize initial embeddings
        with torch.no_grad():
            self.entity_emb.weight.data = torch.nn.functional.normalize(self.entity_emb.weight.data, p=2, dim=1)
            self.relation_emb.weight.data = torch.nn.functional.normalize(self.relation_emb.weight.data, p=2, dim=1)
            self.normal_vectors.weight.data = torch.nn.functional.normalize(self.normal_vectors.weight.data, p=2, dim=1)

    def projection(self, entity_ids, normal_ids):
        """Project entities onto hyperplane defined by normal vector."""
        normals = self.normal_vectors(normal_ids)  # (batch, dim)
        entities = self.entity_emb(entity_ids)  # (batch, dim)

        # Normalize normals
        norms = torch.norm(normals, dim=1, keepdim=True) + 1e-8
        normals_unit = normals / norms

        # Project: e - (e·w)w
        dot = torch.sum(entities * normals_unit, dim=1, keepdim=True)
        proj = entities - dot * normals_unit
        return proj

    def compute_score(self, h_proj, t_proj, r_emb):
        """L2 distance on hyperplane."""
        return torch.sum((h_proj + r_emb - t_proj) ** 2, dim=1)

    def forward(self, pos_triples, neg_triples):
        """
        pos_triples: (batch, 3) - head, tail, relation
        neg_triples: (batch, 3)
        """
        # Positive scores
        h_pos, t_pos, r_pos = pos_triples[:, 0], pos_triples[:, 1], pos_triples[:, 2]
        h_neg, t_neg, r_neg = neg_triples[:, 0], neg_triples[:, 1], neg_triples[:, 2]

        # Project onto hyperplanes
        h_pos_proj = self.projection(h_pos, r_pos)
        t_pos_proj = self.projection(t_pos, r_pos)
        h_neg_proj = self.projection(h_neg, r_neg)
        t_neg_proj = self.projection(t_neg, r_neg)

        r_pos_emb = self.relation_emb(r_pos)
        r_neg_emb = self.relation_emb(r_neg)

        pos_scores = self.compute_score(h_pos_proj, t_pos_proj, r_pos_emb)
        neg_scores = self.compute_score(h_neg_proj, t_neg_proj, r_neg_emb)

        # Margin ranking loss
        loss = torch.clamp(self.margin + pos_scores - neg_scores, min=0).mean()
        return loss

model = TransHModel(
    num_entities=test_dataset.num_entities,
    num_relations=test_dataset.num_relations,
    embedding_dim=100,
    margin=1.0
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
num_epochs = 15

t0 = time.time()
for epoch in range(num_epochs):
    model.train()
    epoch_loss = 0
    batches = 0
    for batch in train_loader:
        pos = batch["pos_triples"].to(device)
        neg = batch["neg_triples"].to(device)

        optimizer.zero_grad()
        loss = model(pos, neg)
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        epoch_loss += loss.item()
        batches += 1

    logger.info(f"Epoch {epoch}: loss={epoch_loss/batches:.4f}")

train_time = time.time() - t0
logger.info(f"Training done in {train_time:.0f}s")

# Evaluate on FULL test set
logger.info("Evaluating on FULL 3134 test triples...")
mrr, h1, h3, h10 = evaluate_filtered(
    model, test_dataset.test_triples, test_dataset.all_triples_set, test_dataset.num_entities
)
logger.info(f"Results - MRR: {mrr:.4f}, Hits@1: {h1:.4f}, Hits@3: {h3:.4f}, Hits@10: {h10:.4f}")

results = {
    "MRR": float(mrr),
    "Hits@1": float(h1),
    "Hits@3": float(h3),
    "Hits@10": float(h10),
    "num_test_triples": 3134,
    "training_time_minutes": train_time / 60,
    "epochs": num_epochs,
    "model": "TransH",
    "embedding_dim": 100,
    "margin": 1.0
}

results_file = f'/root/autodl-tmp/graphrag2/logs/transh_baseline_{ts}_results.json'
with open(results_file, 'w') as f:
    json.dump(results, f, indent=2)

print("RESULTS_JSON:" + json.dumps(results))
'''

    # Write the fixed script to remote
    stdin, stdout, stderr = client.exec_command(f'cat > {remote_path}/scripts/transh_baseline_fixed.py', stdin=subprocess.PIPE)
    stdin.write(fix_script.encode())
    stdin.close()
    stdout.wait()
    print("Script written to remote")

    client.close()

if __name__ == "__main__":
    main()
