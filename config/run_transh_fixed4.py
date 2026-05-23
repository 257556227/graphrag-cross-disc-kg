import paramiko
import json
import time
from pathlib import Path

CONFIG_FILE = Path(__file__).parent / "servers.json"

SCRIPT_CONTENT = '''#!/root/autodl-tmp/conda_envs/test/bin/python
"""TransH baseline on WN18RR - 15 epochs, with proper scoring (negate L2 distance)."""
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
logger.info("TransH Baseline - 15 epochs (dim=100)")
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

        self.entity_embedding = torch.nn.Embedding(num_entities, embedding_dim)
        torch.nn.init.xavier_uniform_(self.entity_embedding.weight)
        self.relation_embedding = torch.nn.Embedding(num_relations, embedding_dim)
        torch.nn.init.xavier_uniform_(self.relation_embedding.weight)
        self.normal_vectors = torch.nn.Embedding(num_relations, embedding_dim)
        torch.nn.init.xavier_uniform_(self.normal_vectors.weight)

        with torch.no_grad():
            self.entity_embedding.weight.data = torch.nn.functional.normalize(self.entity_embedding.weight.data, p=2, dim=1)
            self.relation_embedding.weight.data = torch.nn.functional.normalize(self.relation_embedding.weight.data, p=2, dim=1)
            self.normal_vectors.weight.data = torch.nn.functional.normalize(self.normal_vectors.weight.data, p=2, dim=1)

    def projection(self, entity_ids, normal_ids):
        """Project entities onto hyperplane defined by normal vector."""
        normals = self.normal_vectors(normal_ids)
        entities = self.entity_embedding(entity_ids)

        norms = torch.norm(normals, dim=1, keepdim=True) + 1e-8
        normals_unit = normals / norms

        dot = torch.sum(entities * normals_unit, dim=1, keepdim=True)
        proj = entities - dot * normals_unit
        return proj

    def compute_score(self, h_proj, t_proj, r_emb):
        """L2 distance on hyperplane."""
        return torch.sum((h_proj + r_emb - t_proj) ** 2, dim=1)

    def score(self, h, r, t):
        """Score tail prediction. h, r, t are all (batch,) entity IDs."""
        h_proj = self.projection(h, r)
        t_emb = self.entity_embedding(t)
        r_emb = self.relation_embedding(r)
        # Return NEGATIVE L2 distance so higher = better (evaluation sorts descending)
        scores = -torch.sum((h_proj + r_emb - t_emb) ** 2, dim=1)
        return scores

    def forward(self, pos_triples, neg_triples):
        """
        pos_triples: (batch, 3) - [head, relation, tail] from loader
        neg_triples: (batch, 3) - [head, relation, tail] from loader
        """
        h_pos = pos_triples[:, 0]
        r_pos = pos_triples[:, 1]
        t_pos = pos_triples[:, 2]

        h_neg = neg_triples[:, 0]
        r_neg = neg_triples[:, 1]
        t_neg = neg_triples[:, 2]

        h_pos_proj = self.projection(h_pos, r_pos)
        t_pos_proj = self.projection(t_pos, r_pos)
        h_neg_proj = self.projection(h_neg, r_neg)
        t_neg_proj = self.projection(t_neg, r_neg)

        r_pos_emb = self.relation_embedding(r_pos)
        r_neg_emb = self.relation_embedding(r_neg)

        pos_scores = self.compute_score(h_pos_proj, t_pos_proj, r_pos_emb)
        neg_scores = self.compute_score(h_neg_proj, t_neg_proj, r_neg_emb)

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
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        epoch_loss += loss.item()
        batches += 1

    logger.info(f"Epoch {epoch}: loss={epoch_loss/batches:.4f}")

train_time = time.time() - t0
logger.info(f"Training done in {train_time:.0f}s")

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

    # Write script to remote
    script_path = f'{remote_path}/scripts/transh_baseline_fixed.py'
    stdin, stdout, stderr = client.exec_command(f'cat > {script_path}', bufsize=-1)
    stdin.write(SCRIPT_CONTENT.encode())
    stdin.flush()
    stdin.channel.shutdown_write()
    stdout.channel.recv_exit_status()

    # Make executable and run
    cmd = f'cd {remote_path} && /root/autodl-tmp/conda_envs/test/bin/python scripts/transh_baseline_fixed.py 2>&1'
    stdin, stdout, stderr = client.exec_command(cmd, bufsize=-1)

    channel = stdout.channel
    start_time = time.time()
    timeout = 600

    while True:
        if channel.recv_ready():
            chunk = stdout.read(8192).decode('utf-8', errors='replace')
            print(chunk, end='', flush=True)

            if 'RESULTS_JSON:' in chunk:
                break

        if time.time() - start_time > timeout:
            print("\nTIMEOUT!")
            break

        if channel.exit_status_ready():
            remaining = stdout.read().decode('utf-8', errors='replace')
            if remaining:
                print(remaining, end='', flush=True)
            break

        time.sleep(1)

    stderr_content = stderr.read().decode('utf-8', errors='replace')
    if stderr_content.strip():
        print(f"\nSTDERR: {stderr_content[:500]}")

    client.close()

if __name__ == "__main__":
    main()
