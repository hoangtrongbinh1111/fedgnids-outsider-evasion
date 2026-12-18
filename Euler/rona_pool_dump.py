'''Model-pool transfer dump: score clean graph and given plans with one trained tag; saves per-edge probabilities.
usage: python rona_pool_dump.py --tag T --plans clean P1.pt P2.pt --names clean s0b1 ... --out file.npz'''
import argparse, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rona_run as R
from loaders import rona_hooks as RH
from rona_lag import run_plan
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True); ap.add_argument('--plans', nargs='+'); ap.add_argument('--names', nargs='+')
    ap.add_argument('--out', required=True)
    c = ap.parse_args()
    R.set_seed(0); torch.backends.cudnn.enabled = False
    device = torch.device('cuda')
    from rona_attack import load_model
    a, s, times, loader, model, h0 = load_model(c.tag, device)
    RH.CFG.update(trust=True, trust_mode='frozen', tau0=0.1, cap=30, inject_familiar=True, fam_count=9)
    res = {}
    for pl, nm in zip(c.plans, c.names):
        plan = None if pl == 'clean' else torch.load(pl, map_location='cpu')
        d = run_plan(model, h0, times, s, loader, device, plan)
        for k in ('p0', 'y', 'inj'): res[nm + '_' + k] = d[k]
        print('done', c.tag, nm, len(d['y']), int(d['inj'].sum()), flush=True)
    np.savez_compressed(c.out, **res)
