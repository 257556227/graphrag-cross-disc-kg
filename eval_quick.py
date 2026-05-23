#!/usr/bin/env python
"""Evaluate all baselines on 500 triples - with correct model classes."""
import sys, torch, time, json, logging, os
sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
logger = logging.getLogger()
device = torch.device('cuda')

from models import TransE, RotatE, RGCN, C_TWD_KGE
from models.compex import CompEx as VanillaCompEx  # compex.py (used by run_vanilla_compex.py)
from models.complex import CompEx as ComplexImpl     # complex.py (used by from models import ...)
from models.ctwd_compex_fixed import C_TWD_CompEx
from data.loaders import create_dataloaders
from evaluation.evaluate import evaluate_filtered

_, _, test_loader = create_dataloaders('/root/autodl-tmp/graphrag2/data/wn18rr', batch_size=256, num_workers=0)
test_dataset = test_loader.dataset
eval_triples = test_dataset.test_triples[:500]
PROJECT = '/root/autodl-tmp/graphrag2/ctwd_kge'

def get_actual_emb_dim(path):
    sd = torch.load(path, map_location='cpu')
    if 'model_state_dict' not in sd:
        return 256
    for k in sd['model_state_dict']:
        if 'entity_embedding' in k and 'weight' in k:
            return sd['model_state_dict'][k].shape[-1]
    return 256

def eval_chk(name, Model, path, **kw):
    try:
        actual = get_actual_emb_dim(path)
        logger.info(f"  {name}: checkpoint entity_emb_dim={actual}")

        is_ctwd_compex = Model.__name__ == 'C_TWD_CompEx'
        if is_ctwd_compex:
            model_emb_dim = actual // 2
        else:
            model_emb_dim = actual

        kw = dict(kw)
        kw['embedding_dim'] = model_emb_dim

        m = Model(**kw).to(device)
        sd = torch.load(path, map_location=device)
        m.load_state_dict(sd['model_state_dict'])
        m.eval()
        t1 = time.time()
        r, h1, h3, h10 = evaluate_filtered(m, eval_triples, test_dataset.all_triples_set, test_dataset.num_entities)
        e = time.time() - t1
        est = e * 3134 / 500
        logger.info(f'{name}: MRR={r:.4f} ({e:.0f}s, est={est/60:.1f}min)')
        with open(f'{PROJECT}/logs/{name}_500.json','w') as f:
            json.dump({'name':name,'MRR':float(r),'Hits1':float(h1),'Hits3':float(h3),'Hits10':float(h10),'time':e,'est':est/60,'actual_emb_dim':actual,'model_emb_dim':model_emb_dim}, f)
        return r
    except Exception as ex:
        import traceback
        logger.error(f'{name}: {ex}')
        logger.error(traceback.format_exc()[:500])

# Clear old results
for f in os.listdir(f'{PROJECT}/logs/'):
    if f.endswith('_500.json'):
        os.remove(f'{PROJECT}/logs/' + f)

logger.info("=== Baseline Models (256 dim, using compex.py) ===")
eval_chk('TransE', TransE, f'{PROJECT}/checkpoints/transe_best.pt',
         num_entities=test_dataset.num_entities, num_relations=test_dataset.num_relations, embedding_dim=256, margin=1.0)

eval_chk('RotatE', RotatE, f'{PROJECT}/checkpoints/rotate_best.pt',
         num_entities=test_dataset.num_entities, num_relations=test_dataset.num_relations, embedding_dim=256, margin=1.0)

# Use compex.py for vanilla_compex checkpoint (which was trained with compex.py)
eval_chk('CompEx-vanilla', VanillaCompEx, f'{PROJECT}/checkpoints/vanilla_compex_20260510_014646.pt',
         num_entities=test_dataset.num_entities, num_relations=test_dataset.num_relations, embedding_dim=256, margin=1.0)

# Use complex.py for compex_best.pt (pretrained, uses complex.py)
eval_chk('CompEx', ComplexImpl, f'{PROJECT}/checkpoints/compex_best.pt',
         num_entities=test_dataset.num_entities, num_relations=test_dataset.num_relations, embedding_dim=256, margin=1.0)

eval_chk('RGCN', RGCN, f'{PROJECT}/checkpoints/rgcn_best.pt',
         num_entities=test_dataset.num_entities, num_relations=test_dataset.num_relations, embedding_dim=256)

logger.info("=== C-TWD-KGE ===")
eval_chk('C-TWD-KGE', C_TWD_KGE, f'{PROJECT}/checkpoints/ctwd_kge_15ep_20260509_141834.pt',
         num_entities=test_dataset.num_entities, num_relations=test_dataset.num_relations, embedding_dim=256,
         margin=1.0, lambda_community=0.1, gamma_intra=0.01, alpha_logit_init=0.0, beta_logit_init=0.0)

logger.info("=== C-TWD-CompEx (checkpoint has 512 internal, so model needs 256) ===")
eval_chk('C-TWD-CompEx-l005', C_TWD_CompEx, f'{PROJECT}/checkpoints/ctwd_compex_l005_20260510_020656.pt',
         num_entities=test_dataset.num_entities, num_relations=test_dataset.num_relations, embedding_dim=256,
         margin=1.0, lambda_community=0.05, alpha_logit_init=-2.0, beta_logit_init=-2.0)

eval_chk('C-TWD-CompEx-fixed', C_TWD_CompEx, f'{PROJECT}/checkpoints/ctwd_compex_fixed_20260510_023906.pt',
         num_entities=test_dataset.num_entities, num_relations=test_dataset.num_relations, embedding_dim=256,
         margin=1.0, lambda_community=0.05, alpha_logit_init=-2.0, beta_logit_init=-2.0)

eval_chk('C-TWD-CompEx-l02', C_TWD_CompEx, f'{PROJECT}/checkpoints/ctwd_compex_l02_20260510_030220.pt',
         num_entities=test_dataset.num_entities, num_relations=test_dataset.num_relations, embedding_dim=256,
         margin=1.0, lambda_community=0.2, alpha_logit_init=-2.0, beta_logit_init=-2.0)

logger.info('ALL DONE')