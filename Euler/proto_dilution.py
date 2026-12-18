"""
Prototype of a dilution-gap detector (new idea, 2026-12-10).

Covering-edge attacks work by pulling a malicious node's embedding toward benign regions via
NEW neighbors. So score every test edge under two inference regimes on the SAME trained GCN:
  p_full  : standard aggregation (all neighbors)            -> good ranking, fooled by covering edges
  p_trust : hard-filter aggregation (frozen trust, tau0=0, cap=1; edges unseen in train+val get
            weight 0 in aggregation)                        -> robust, but poor clean ranking
Combined detector: p_comb = min(p_full, p_trust). An edge is benign only if it looks benign with
AND without its new neighbors. Threshold-free / fixed-FPR comparison, no retraining.

    python Euler/proto_dilution.py --tag F_entente_gcn_s0 --plan_full plan_b1.pt \
        --plan_trust plan_b1_ptfrozen_t0_c1.pt --cpu 1 --threads 8
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rona_run as R
from rona_attack import load_model
from loaders import rona_hooks as RH


def set_regime(kind):
    if kind == 'full':
        RH.CFG['trust'] = False
    else:  # trusted-only hard filter
        RH.CFG['trust'] = True
        RH.CFG['trust_mode'] = 'frozen'
        RH.CFG['tau0'] = 0.0
        RH.CFG['cap'] = 1


def score(model, h0, times, s, loader, device, plan):
    _, raw = R.evaluate(model, h0, times, s, loader, device,
                        test_inject=plan, return_raw=True)
    return np.asarray(raw['p'], dtype=np.float64), np.asarray(raw['y'], dtype=np.int64)


def ap_auc(p, y):
    # p low = anomalous; anomaly score = 1 - p; positives are malicious (y==1)
    from sklearn.metrics import average_precision_score, roc_auc_score
    a = 1.0 - p
    return average_precision_score(y, a), roc_auc_score(y, a)


def sr_at_fpr(p, y, fpr_target):
    """miss rate (fraction of malicious scored benign) at a threshold giving fpr_target on benign."""
    benign = p[y == 0]
    mal = p[y == 1]
    thr = np.quantile(benign, fpr_target)   # benign below thr are the FPs (anomalous)
    missed = (mal > thr).mean()             # malicious above thr are missed (look benign)
    return float(missed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--plan_full', default=None, help='plan optimized vs plain GCN (basename in tag dir)')
    ap.add_argument('--plan_trust', default=None, help='plan optimized vs hard filter (basename in tag dir)')
    ap.add_argument('--cpu', type=int, default=1)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    c = ap.parse_args()
    R.set_seed(c.seed)
    device = torch.device('cpu') if c.cpu else torch.device('cuda')
    if c.cpu:
        torch.set_num_threads(c.threads)
    tagdir = os.path.join(R.OUT_ROOT, c.tag)

    def load_plan(name):
        if not name:
            return None
        return torch.load(os.path.join(tagdir, name), map_location='cpu')

    results = {}
    for label, planname in [('clean', None), ('atk_full', c.plan_full), ('atk_trust', c.plan_trust)]:
        plan = load_plan(planname)
        if label != 'clean' and plan is None:
            continue
        pv, yv = {}, {}
        for regime in ('full', 'trust'):
            a, s, times, loader, model, h0 = load_model(c.tag, device)
            set_regime(regime)   # must be AFTER load_model (load_model resets CFG)
            p, y = score(model, h0, times, s, loader, device, plan)
            pv[regime] = p
            yv[regime] = y
        assert np.array_equal(yv['full'], yv['trust']), 'edge sets differ across regimes'
        y = yv['full']
        comb = np.minimum(pv['full'], pv['trust'])
        results[label] = dict(y=y, full=pv['full'], trust=pv['trust'], comb=comb)
        print('== %s ==  n_mal=%d n_benign=%d' % (label, (y == 1).sum(), (y == 0).sum()), flush=True)
        for name, p in (('full', pv['full']), ('trust', pv['trust']), ('comb', comb)):
            AP, AUC = ap_auc(p, y)
            sr1 = sr_at_fpr(p, y, 0.01)
            sr01 = sr_at_fpr(p, y, 0.001)
            print('   %-6s AP=%.3f AUC=%.3f  SR@1%%FPR=%.3f  SR@0.1%%FPR=%.3f'
                  % (name, AP, AUC, sr1, sr01), flush=True)

    out = os.path.join(tagdir, 'proto_dilution.npz')
    np.savez_compressed(out, **{f'{k}_{kk}': vv for k, d in results.items() for kk, vv in d.items()})
    print('saved', out, flush=True)


if __name__ == '__main__':
    main()
