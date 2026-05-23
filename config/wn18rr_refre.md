# WN18RR Dataset Reference

## Source

- URL: https://data.dgl.ai/dataset/WN18RR.zip
- Location on server: `/root/autodl-tmp/graphrag2/data/wn18rr/WN18RR/`
- Downloaded: May 2, 2026

## Format

Plain text, tab-separated, no header.

```
entity1\trelation\tentity2
```

Example lines from train.txt:
```
00260881	_hypernym	00260622
01332730	_derivationally_related_form	03122748
06066555	_derivationally_related_form	00645415
```

## File Line Counts

| File       | Lines   |
|------------|---------|
| train.txt  | 86835   |
| valid.txt  | 3034    |
| test.txt   | 3134    |

Note: These differ from the expected values (772325/8304/7374). The DGL WN18RR dataset contains 86,835 training triplets, not 772,325. This is the correct WN18RR dataset (a reduced version of WN18, with inverse relations removed to make it suitable for benchmarking).

## Entity Representation

Entities are identified by 8-digit numeric codes (e.g., `00260881`, `01332730`). These are synset offsets in WordNet.

The entity names can be enriched with descriptions from `wordnet-mlj12-definitions.txt`. Each line in the definitions file has:
```
entity_id\tword_pos_tag\tdescription
```

Example (from SimKGC data copy):
```
14854262	__stool_NN_2	solid excretory product evacuated from the bowels
```

After stripping the `__` prefix and POS suffix, entities map to readable names like "stool, solid excretory product evacuated from the bowels".

## Relation Types (11 total)

| Relation                       | Count   |
|--------------------------------|---------|
| _hypernym                      | 34,796  |
| _derivationally_related_form   | 29,715  |
| _member_meronym                |  7,402  |
| _has_part                      |  4,816  |
| _synset_domain_topic_of        |  3,116  |
| _instance_hypernym             |  2,921  |
| _also_see                      |  1,299  |
| _verb_group                    |  1,138  |
| _member_of_domain_region       |    923  |
| _member_of_domain_usage        |    629  |
| _similar_to                    |     80  |

## How Each Reference Project Loads/Uses the Data

### SimKGC (`/root/autodl-tmp/graphrag2/third_party/SimKGC/`)

SimKGC stores a pre-processed copy in `data/WN18RR/`:
- `train.txt`, `valid.txt`, `test.txt` - same format as raw data
- `entities.dict` - integer ID to entity code mapping (0-indexed)
- `relations.dict` - integer ID to relation string mapping
- `wordnet-mlj12-definitions.txt` - entity descriptions

**Data loading** (`triplet.py`, `dict_hub.py`):
- `TripletDict` class loads JSON files (e.g., `train.txt.json`) containing a list of triplets with fields: `head_id`, `tail_id`, `relation`
- `EntityDict` class loads `entities.json` with fields: `entity_id`, `entity`, `entity_desc`
- `LinkGraph` builds an adjacency list from training triplets
- `doc.py` provides `Example` objects that resolve entity IDs to names/descriptions via `EntityDict`

**Configuration** (`config.py`):
- `--task wn18rr` selects WN18RR mode
- `--train-path`, `--valid-path` specify paths to JSON files

**Entity name parsing** (`doc.py` `_parse_entity_name`):
- For WN18RR, entity names like `family_alcidae_NN_1` are split and the POS suffix stripped to get the base name

### kg-bert (`/root/autodl-tmp/graphrag2/third_party/kg-bert/`)

kg-bert stores processed data in `data/WN18RR/`:
- `train.tsv`, `dev.tsv`, `test.tsv` - same tab-separated format as raw data
- `entities.txt` - unique entity codes across train/dev/test
- `relations.txt` - unique relation strings
- `entity2text.txt` - entity code to readable name + description mapping
- `relation2text.txt` - relation to human-readable description
- `wordnet-mlj12-definitions.txt` - source descriptions

**Data loading** (`preprocessing.py`):
- Reads TSV files directly: `head\trelation\ttail`
- Extracts unique entities and relations by scanning all splits
- Builds `entity2text.txt` by parsing wordnet definitions (strips POS tags like `_NN_`, `_JJ_`, `_VB_`, `_RB_`)
- Example: `14854262	__stool_NN_2	solid excretory product...` becomes `14854262	stool, solid excretory product evacuated from the bowels`

**Entity to text format**:
```
entity_code\treadable_name, description
```

### RAA-KGC (`/root/autodl-tmp/graphrag2/third_party/RAA-KGC/Improved-Negative-Search-for-KGC/`)

RAA-KGC converts the raw `.txt` files to JSON using `preprocess.py`.

**Preprocessing** (`preprocess.py`):
- Reads `wordnet-mlj12-definitions.txt` to build entity ID to (word, description) mapping
- Converts each line of train/valid/test to JSON with fields: `head_id`, `head`, `relation`, `tail_id`, `tail`
- Normalizes relations by replacing `_` with spaces (e.g., `_hypernym` -> `hypernym`)
- Saves as `train.txt.json`, etc.

**Data loading** (`doc.py` `load_data`):
- Loads JSON files directly
- Optionally adds forward/backward triplets
- Returns list of `Example` objects with resolved entity names

**Configuration** (`config.py`):
- `--task wn18rr` selects WN18RR mode
- `--train-path` default: `WN18RR_v1/train.txt.json`
- `--valid-path` default: `WN18RR_v1/test.txt.json`

## Summary

All three projects expect WN18RR in tab-separated format (`head\trelation\ttail`), but they differ in how they enrich entity names:

- **SimKGC**: Uses JSON with `head_id`/`tail_id` references to an entity dictionary that provides names and descriptions. Handles POS-tagged entity names specially.
- **kg-bert**: Pre-processes entity codes into `entity2text.txt` with readable names and descriptions. Reads TSV directly.
- **RAA-KGC**: Converts raw TXT to JSON with pre-resolved entity names. Normalizes relation strings by replacing underscores with spaces.
