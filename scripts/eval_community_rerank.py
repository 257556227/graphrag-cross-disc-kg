#!/usr/bin/env python3
"""
SimKGC evaluation with community-enhanced re-ranking.
Usage: python eval_community_rerank.py [community_weight]
"""
import paramiko
import sys
import base64

SSH_HOST = "connect.westc.seetacloud.com"
SSH_PORT = 47709
SSH_USER = "root"
SSH_PASS = "mDokHTk9WBWk"
PYTHON_PATH = "/root/autodl-tmp/conda_envs/test/bin/python"
SIMKGC_DIR = "/root/autodl-tmp/graphrag2/third_party/SimKGC"


def ssh_connect():
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(SSH_HOST, port=SSH_PORT, username=SSH_USER, password=SSH_PASS)
    return client


def run_command(client, cmd, timeout=600):
    print(f"\n>>> {cmd[:150]}...")
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    out = stdout.read().decode('utf-8')
    err = stderr.read().decode('utf-8')
    print(out[-2000:] if len(out) > 2000 else out)
    if err:
        print(f"STDERR: {err[-1000:]}")
    return out, err


def main():
    community_weight = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
    print(f"=== Community-Enhanced Re-ranking (community_weight={community_weight}) ===")

    client = ssh_connect()

    # Create modified evaluate script on remote
    eval_script = f'''
import os, sys, json, tqdm, torch
from time import time
from typing import List, Tuple
from dataclasses import dataclass, asdict

os.chdir("{SIMKGC_DIR}")
sys.path.insert(0, "{SIMKGC_DIR}")

from config import args
from doc import load_data, Example
from predict import BertPredictor
from dict_hub import get_entity_dict, get_all_triplet_dict, get_link_graph
from triplet import EntityDict
from logger_config import logger

COMMUNITY_WEIGHT = {community_weight}

entity_dict = get_entity_dict()
all_triplet_dict = get_all_triplet_dict()

# Load community mapping
community_map = {{}}
comm_entities = {{}}
with open(os.path.join(os.path.dirname(args.valid_path), 'community_map.json'), 'r') as f:
    raw_map = json.load(f)
    for eid, cid in raw_map.items():
        community_map[eid] = cid

for eid, cid in community_map.items():
    if cid not in comm_entities:
        comm_entities[cid] = set()
    idx = entity_dict.entity_to_idx(eid)
    if idx is not None:
        comm_entities[cid].add(idx)

logger.info(f"Communities: {{len(comm_entities)}}")

@torch.no_grad()
def compute_metrics_community(hr_tensor, entities_tensor, target, examples, k=3, batch_size=256):
    total = hr_tensor.size(0)
    entity_cnt = len(entity_dict)
    target = torch.LongTensor(target).unsqueeze(-1).to(hr_tensor.device)
    ranks = []
    mean_rank, mrr, hit1, hit3, hit10 = 0, 0, 0, 0, 0

    from rerank import rerank_by_graph

    for start in tqdm.tqdm(range(0, total, batch_size)):
        end = start + batch_size
        batch_score = torch.mm(hr_tensor[start:end, :], entities_tensor.t())
        batch_target = target[start:end]

        # Original graph-based re-ranking
        rerank_by_graph(batch_score, examples[start:end], entity_dict=entity_dict)

        # Community-enhanced re-ranking
        if COMMUNITY_WEIGHT > 1e-6:
            for idx in range(batch_score.size(0)):
                cur_ex = examples[start + idx]
                head_id = cur_ex.head_id
                if head_id in community_map:
                    cid = community_map[head_id]
                    if cid in comm_entities:
                        comm_idx_list = list(comm_entities[cid])
                        comm_indices = torch.LongTensor(comm_idx_list).to(batch_score.device)
                        delta = torch.tensor([COMMUNITY_WEIGHT for _ in comm_idx_list]).to(batch_score.device)
                        batch_score[idx].index_add_(0, comm_indices, delta)

        # Filter known triplets
        for idx in range(batch_score.size(0)):
            cur_ex = examples[start + idx]
            gold_neighbor_ids = all_triplet_dict.get_neighbors(cur_ex.head_id, cur_ex.relation)
            mask_indices = [entity_dict.entity_to_idx(e_id) for e_id in gold_neighbor_ids if e_id != cur_ex.tail_id]
            mask_indices = torch.LongTensor(mask_indices).to(batch_score.device)
            batch_score[idx].index_fill_(0, mask_indices, -1)

        batch_sorted_score, batch_sorted_indices = torch.sort(batch_score, dim=-1, descending=True)
        target_rank = torch.nonzero(batch_sorted_indices.eq(batch_target).long(), as_tuple=False)
        for idx in range(batch_score.size(0)):
            idx_rank = target_rank[idx].tolist()
            cur_rank = idx_rank[1] + 1
            mean_rank += cur_rank
            mrr += 1.0 / cur_rank
            hit1 += 1 if cur_rank <= 1 else 0
            hit3 += 1 if cur_rank <= 3 else 0
            hit10 += 1 if cur_rank <= 10 else 0
            ranks.append(cur_rank)

    metrics = {{'mean_rank': mean_rank, 'mrr': mrr, 'hit@1': hit1, 'hit@3': hit3, 'hit@10': hit10}}
    return {{k: round(v / total, 4) for k, v in metrics.items()}}

def eval_single_direction(predictor, entity_tensor, eval_forward=True, batch_size=256):
    examples = load_data(args.valid_path, add_forward_triplet=eval_forward, add_backward_triplet=not eval_forward)
    hr_tensor, _ = predictor.predict_by_examples(examples)
    hr_tensor = hr_tensor.to(entity_tensor.device)
    target = [entity_dict.entity_to_idx(ex.tail_id) for ex in examples]
    metrics = compute_metrics_community(hr_tensor=hr_tensor, entities_tensor=entity_tensor, target=target, examples=examples, batch_size=batch_size)
    eval_dir = 'forward' if eval_forward else 'backward'
    logger.info('{{}} metrics: {{}}'.format(eval_dir, json.dumps(metrics)))
    return metrics

def main():
    predictor = BertPredictor()
    predictor.load(ckt_path=args.eval_model_path)
    entity_tensor = predictor.predict_by_entities(entity_dict.entity_exs)
    forward_metrics = eval_single_direction(predictor, entity_tensor=entity_tensor, eval_forward=True)
    backward_metrics = eval_single_direction(predictor, entity_tensor=entity_tensor, eval_forward=False)
    metrics = {{k: round((forward_metrics[k] + backward_metrics[k]) / 2, 4) for k in forward_metrics}}
    logger.info('Averaged: {{}}'.format(json.dumps(metrics)))
    result_file = '{{}}/community_rerank_w{{}}.json'.format(os.path.dirname(args.eval_model_path), COMMUNITY_WEIGHT)
    with open(result_file, 'w') as f:
        json.dump({{'community_weight': COMMUNITY_WEIGHT, 'forward': forward_metrics, 'backward': backward_metrics, 'averaged': metrics}}, f, indent=2)
    logger.info('Saved to {{}}'.format(result_file))

if __name__ == '__main__':
    main()
'''

    # Upload script via SFTP
    sftp = client.open_sftp()
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False, encoding='utf-8') as f:
        f.write(eval_script)
        local_tmp = f.name
    sftp.put(local_tmp, f'{SIMKGC_DIR}/evaluate_community.py')
    os.unlink(local_tmp)
    sftp.close()
    print("Script uploaded via SFTP")

    # Run evaluation
    print(f"\n=== Running evaluation (community_weight={community_weight}) ===")
    out, err = run_command(client, f"""
        cd {SIMKGC_DIR}
        {PYTHON_PATH} evaluate_community.py \
            --task WN18RR \
            --is-test \
            --eval-model-path checkpoint/wn18rr/model_best.mdl \
            --neighbor-weight 0.05 \
            --rerank-n-hop 5 \
            --train-path data/WN18RR/train.txt.json \
            --valid-path data/WN18RR/test.txt.json \
            2>&1 | tee eval_community_w{community_weight}.txt
    """, timeout=600)

    # Get results
    print("\n=== Results ===")
    run_command(client, f"""
        cd {SIMKGC_DIR}
        tail -20 eval_community_w{community_weight}.txt
        echo "---"
        cat checkpoint/wn18rr/community_rerank_w{community_weight}.json 2>/dev/null || echo "No result file"
    """)

    client.close()


if __name__ == '__main__':
    import os
    main()
