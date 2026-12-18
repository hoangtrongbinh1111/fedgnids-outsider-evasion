import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rona_run as R
from rona_attack import load_model
from loaders import rona_hooks as RH

torch.set_num_threads(8)
dev = torch.device('cpu')
tag = 'F_entente_gcn_s0'

def srun(set_after):
    a, s, times, loader, model, h0 = load_model(tag, dev)
    if set_after:
        RH.CFG['trust'] = True; RH.CFG['trust_mode'] = 'frozen'; RH.CFG['tau0'] = 0.0; RH.CFG['cap'] = 1
    res, raw = R.evaluate(model, h0, times, s, loader, dev, return_raw=True)
    p = np.asarray(raw['p']); y = np.asarray(raw['y'])
    sr = (p[y==1] > res['cutoff']).mean()
    print('set_after=%s trust=%s SR=%.3f AP=%.3f cutoff=%.4f' % (set_after, RH.CFG['trust'], sr, res['AP'], res['cutoff']), flush=True)

print('CFG trust default:', RH.CFG['trust'])
srun(False)
srun(True)
