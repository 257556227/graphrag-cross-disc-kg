#!/usr/bin/env python3
"""
Agricultural KG Data Conversion Script
Converts GraphRAG parquet+CSV outputs to SimKGC format (TSV + JSON).
Runs on remote server via SSH.

Generates:
  - train.txt, valid.txt, test.txt (TSV: head\trelation\ttail)
  - train.txt.json, valid.txt.json, test.txt.json (SimKGC JSON)
  - entities.json (entity dictionary for SimKGC)
  - community_map.json (entity_name -> community_id_int)

Usage: python prepare_agricultural_data.py
"""
import paramiko
import json
import os
import sys

SSH_HOST = "connect.westc.seetacloud.com"
SSH_PORT = 47709
SSH_USER = "root"
SSH_PASS = "mDokHTk9WBWk"
PYTHON_PATH = "/root/autodl-tmp/conda_envs/test/bin/python"
REMOTE_PATH = "/root/autodl-tmp/graphrag2"
ARTIFACTS_DIR = f"{REMOTE_PATH}/output/artifacts"
OUTPUT_DIR = f"{REMOTE_PATH}/data/agricultural"


def ssh_connect():
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(SSH_HOST, port=SSH_PORT, username=SSH_USER, password=SSH_PASS)
    return client


def run_command(client, cmd, timeout=300):
    print(f"\n>>> {cmd[:200]}...")
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    out = stdout.read().decode('utf-8')
    err = stderr.read().decode('utf-8')
    if out:
        print(out[-3000:] if len(out) > 3000 else out)
    if err:
        print(f"STDERR: {err[-1000:]}")
    return out, err


def main():
    print("=== Agricultural KG Data Conversion ===")
    client = ssh_connect()

    # Step 0: Create output directory
    run_command(client, f"mkdir -p {OUTPUT_DIR}")

    # Step 1: Check GraphRAG artifacts exist
    out, _ = run_command(client, f"ls -la {ARTIFACTS_DIR}/entities.parquet {ARTIFACTS_DIR}/relationships.parquet {ARTIFACTS_DIR}/community_mapping.csv 2>&1")
    if "No such file" in out:
        print("ERROR: GraphRAG artifacts not found!")
        client.close()
        sys.exit(1)

    # Step 2: Run conversion script on remote
    # We upload a Python script to the remote and execute it there
    conversion_script = f'''
import pandas as pd
import json
import random
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
log = logging.getLogger(__name__)

ARTIFACTS_DIR = "{ARTIFACTS_DIR}"
OUTPUT_DIR = "{OUTPUT_DIR}"

# --- 1. Load entities ---
log.info("Loading entities.parquet...")
entities_df = pd.read_parquet(f"{{ARTIFACTS_DIR}}/entities.parquet")
log.info(f"Loaded {{len(entities_df)}} entities, columns: {{list(entities_df.columns)}}")

entity_map = dict(zip(entities_df['id'], entities_df['name']))         # id -> name
entity_desc_map = dict(zip(entities_df['id'], entities_df['description']))  # id -> desc
name_to_desc = {{entity_map[eid]: desc for eid, desc in entity_desc_map.items() if eid in entity_map}}

# --- 2. Load relationships ---
log.info("Loading relationships.parquet...")
rels_df = pd.read_parquet(f"{{ARTIFACTS_DIR}}/relationships.parquet")
log.info(f"Loaded {{len(rels_df)}} relationship rows, columns: {{list(rels_df.columns)}}")

# Map entity IDs to names
rels_df['head'] = rels_df['source'].map(entity_map)
rels_df['tail'] = rels_df['target'].map(entity_map)

# Use 'relation' column if exists, otherwise default to 'related_to'
if 'relation' in rels_df.columns:
    rels_df['relation'] = rels_df['relation'].fillna('related_to')
else:
    rels_df['relation'] = 'related_to'
    log.info("No 'relation' column found, using default 'related_to'")

# Filter: both head and tail must have valid names, no self-loops
original_count = len(rels_df)
rels_df = rels_df.dropna(subset=['head', 'tail'])
rels_df = rels_df[rels_df['head'] != rels_df['tail']]
rels_df = rels_df.drop_duplicates(subset=['head', 'relation', 'tail'])
triples = list(zip(rels_df['head'], rels_df['relation'], rels_df['tail']))
log.info(f"Extracted {{len(triples)}} unique triples (from {{original_count}} rows, dropped {{original_count - len(triples)}})")

# --- 3. Split: 80% train, 10% valid, 10% test ---
random.seed(42)
random.shuffle(triples)
n = len(triples)
train_triples = triples[:int(0.8*n)]
valid_triples = triples[int(0.8*n):int(0.9*n)]
test_triples = triples[int(0.9*n):]
log.info(f"Split: train={{len(train_triples)}}, valid={{len(valid_triples)}}, test={{len(test_triples)}}")

# --- 4. Save TSV files ---
for name, data in [('train', train_triples), ('valid', valid_triples), ('test', test_triples)]:
    path = f"{{OUTPUT_DIR}}/{{name}}.txt"
    with open(path, 'w', encoding='utf-8') as f:
        for h, r, t in data:
            f.write(f"{{h}}\\t{{r}}\\t{{t}}\\n")
    log.info(f"Saved {{path}} ({{len(data)}} triples)")

# --- 5. Generate SimKGC JSON files ---
for name, data in [('train', train_triples), ('valid', valid_triples), ('test', test_triples)]:
    examples = [{{'head_id': h, 'head': h, 'relation': r, 'tail_id': t, 'tail': t}}
                for h, r, t in data]
    path = f"{{OUTPUT_DIR}}/{{name}}.txt.json"
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(examples, f, ensure_ascii=False, indent=2)
    log.info(f"Saved {{path}} ({{len(examples)}} examples)")

# --- 6. Generate entities.json ---
all_entities = set()
for h, r, t in triples:
    all_entities.add(h)
    all_entities.add(t)
entities_list = [{{'entity_id': name, 'entity': name, 'entity_desc': name_to_desc.get(name, '')}}
                 for name in sorted(all_entities)]
entities_path = f"{{OUTPUT_DIR}}/entities.json"
with open(entities_path, 'w', encoding='utf-8') as f:
    json.dump(entities_list, f, ensure_ascii=False, indent=2)
log.info(f"Saved {{entities_path}} ({{len(entities_list)}} entities)")

# --- 7. Community mapping (level-0 only) ---
log.info("Loading community_mapping.csv...")
comm_df = pd.read_csv(f"{{ARTIFACTS_DIR}}/community_mapping.csv")
log.info(f"Loaded {{len(comm_df)}} community mapping rows, columns: {{list(comm_df.columns)}}")
log.info(f"Levels: {{sorted(comm_df['level'].unique())}}")

comm_l0 = comm_df[comm_df['level'] == 0]
community_map = {{}}
for _, row in comm_l0.iterrows():
    name = entity_map.get(row['entity_id'])
    if name:
        community_map[name] = int(row['community_id'])

comm_path = f"{{OUTPUT_DIR}}/community_map.json"
with open(comm_path, 'w', encoding='utf-8') as f:
    json.dump(community_map, f, ensure_ascii=False)
log.info(f"Saved {{comm_path}} ({{len(community_map)}} entities mapped to communities)")

# --- 8. Validation ---
# Check community coverage
entities_in_triples = all_entities
covered = entities_in_triples & set(community_map.keys())
coverage = len(covered) / len(entities_in_triples) * 100 if entities_in_triples else 0
log.info(f"Community coverage: {{len(covered)}}/{{len(entities_in_triples)}} ({{coverage:.1f}}%)")

# Check no duplicates across splits
train_set = set(train_triples)
valid_set = set(valid_triples)
test_set = set(test_triples)
log.info(f"Train-valid overlap: {{len(train_set & valid_set)}}")
log.info(f"Train-test overlap: {{len(train_set & test_set)}}")
log.info(f"Valid-test overlap: {{len(valid_set & test_set)}}")

# Check JSON format
with open(f"{{OUTPUT_DIR}}/train.txt.json", 'r', encoding='utf-8') as f:
    sample = json.load(f)
    assert len(sample) > 0, "Empty train.txt.json!"
    first = sample[0]
    assert 'head_id' in first and 'head' in first and 'relation' in first and 'tail_id' in first and 'tail' in first
    log.info(f"JSON format OK. Sample: {{first}}")

log.info("=== Conversion complete! ===")
'''

    # Upload conversion script
    sftp = client.open_sftp()
    script_path = f"{REMOTE_PATH}/scripts/prepare_agricultural_data.py"
    with sftp.open(script_path, 'w') as f:
        f.write(conversion_script)
    sftp.close()
    print(f"Uploaded conversion script to {script_path}")

    # Run conversion script
    print("\n=== Running data conversion on remote ===")
    out, err = run_command(client, f"cd {REMOTE_PATH} && {PYTHON_PATH} scripts/prepare_agricultural_data.py", timeout=600)

    # Verify outputs
    print("\n=== Verifying outputs ===")
    out, _ = run_command(client, f"""
        ls -lh {OUTPUT_DIR}/
        echo "---"
        wc -l {OUTPUT_DIR}/train.txt {OUTPUT_DIR}/valid.txt {OUTPUT_DIR}/test.txt
        echo "---"
        {PYTHON_PATH} -c "
import json
with open('{OUTPUT_DIR}/community_map.json') as f:
    cm = json.load(f)
with open('{OUTPUT_DIR}/train.txt.json') as f:
    train = json.load(f)
entities_in_train = set()
for ex in train:
    entities_in_train.add(ex['head_id'])
    entities_in_train.add(ex['tail_id'])
covered = entities_in_train & set(cm.keys())
print(f'Community map: {{len(cm)}} entities')
print(f'Train entities: {{len(entities_in_train)}}')
print(f'Coverage: {{len(covered)}}/{{len(entities_in_train)}} ({{len(covered)/len(entities_in_train)*100:.1f}}%)')
print(f'Sample community_map entry: {{list(cm.items())[:3]}}')
"
    """)

    print("\n=== Step 1 Complete ===")
    client.close()


if __name__ == '__main__':
    main()
