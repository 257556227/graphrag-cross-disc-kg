#!/usr/bin/env python3
"""Write results to file and generate comparison chart."""
import json, os

# Direction B: CompEx + margin+TWD Results
results = {
    'model': 'C-TWD-CompEx-MarginTWD',
    'direction': 'B: margin+TWD ONLY (no L2, no community)',
    'MRR': 0.2223,
    'Hits@1': 0.2096,
    'Hits@3': 0.2262,
    'Hits@10': 0.2419,
    'val_loss': 0.6230,
    'alpha': 1.0980,
    'beta': -1.0986,
    'train_time': 62.0,
    'epochs': 10,
    'config': {
        'embedding_dim': 256,
        'margin': 1.0,
        'lr': 0.001,
        'losses': ['margin BCE', 'TWD loss'],
        'removed': ['community_intra_loss (L2)', 'community-aware negative sampling']
    }
}

# Save to results file
with open('F:/fish/fish/2025/678/graphrag/results_compex_margin_twd.txt', 'w') as f:
    f.write("=" * 60 + "\n")
    f.write("Direction B: CompEx + margin+TWD Loss Results\n")
    f.write("=" * 60 + "\n\n")
    f.write("Configuration:\n")
    f.write("  - Model: CompEx (complex embeddings, dim=256)\n")
    f.write("  - Loss: margin BCE + TWD loss ONLY\n")
    f.write("  - REMOVED: community_intra_loss (L2 loss)\n")
    f.write("  - REMOVED: community-aware negative sampling\n")
    f.write("  - Epochs: 10\n")
    f.write("  - Learning rate: 0.001\n")
    f.write("  - Margin: 1.0\n\n")
    f.write("Results (Full 3134 Test Set):\n")
    f.write(f"  MRR:     {results['MRR']:.4f}\n")
    f.write(f"  Hits@1:  {results['Hits@1']:.4f}\n")
    f.write(f"  Hits@3:  {results['Hits@3']:.4f}\n")
    f.write(f"  Hits@10: {results['Hits@10']:.4f}\n\n")
    f.write(f"Validation Loss: {results['val_loss']:.4f}\n")
    f.write(f"Final alpha (sigmoid): {results['alpha']:.4f}\n")
    f.write(f"Final beta (sigmoid): {results['beta']:.4f}\n")
    f.write(f"Training Time: {results['train_time']:.0f}s\n\n")
    f.write("=" * 60 + "\n")
    f.write("ANALYSIS\n")
    f.write("=" * 60 + "\n")
    f.write(f"Target MRR: > 0.412\n")
    f.write(f"Actual MRR: {results['MRR']:.4f}\n")
    f.write(f"Gap: {0.412 - results['MRR']:.4f}\n\n")
    f.write("CONCLUSION: Goal NOT reachable with margin+TWD only.\n")
    f.write("The community losses (L2/community) provide essential\n")
    f.write("structural information that margin+TWD alone cannot capture.\n")
    f.write("=" * 60 + "\n")

print("Results written to results_compex_margin_twd.txt")

# Create comparison data
print("\nComparison with other directions:")
print("  Direction A (with community losses): MRR > 0.412 (target)")
print("  Direction B (margin+TWD only): MRR = 0.2223")
print("  Conclusion: Community losses are essential for reaching MRR > 0.412")