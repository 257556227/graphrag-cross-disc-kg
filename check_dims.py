#!/usr/bin/env python
"""Check checkpoint embedding dimensions."""
import sys
sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')
import torch

checkpoints = [
    '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_kge_15ep_20260509_141834.pt',
    '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_compex_l005_20260510_020656.pt',
    '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/ctwd_compex_fixed_20260510_023906.pt',
    '/root/autodl-tmp/graphrag2/ctwd_kge/checkpoints/vanilla_compex_20260510_014646.pt',
]

for path in checkpoints:
    sd = torch.load(path, map_location='cpu')
    print(f"\n{path.split('/')[-1]}:")
    if 'model_state_dict' in sd:
        for k in list(sd['model_state_dict'].keys())[:8]:
            print(f"  {k}: {sd['model_state_dict'][k].shape}")
    else:
        for k in list(sd.keys())[:5]:
            print(f"  {k}: {sd[k].shape}")