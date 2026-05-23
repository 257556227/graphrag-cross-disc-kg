import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from transformers import BertModel, BertTokenizer

print("Loading BGE model...")
model = BertModel.from_pretrained('/root/autodl-tmp/BAAI/bge-large-zh-v1___5')
print(f"Model loaded: {model}")
print(f"Hidden size: {model.config.hidden_size}")