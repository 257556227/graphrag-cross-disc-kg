from huggingface_hub import snapshot_download
print("Downloading bert-base-uncased...")
snapshot_download("bert-base-uncased")
print("Done!")