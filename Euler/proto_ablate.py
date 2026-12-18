"""
Prototype (2026-12-10): min-over-random-neighbour-ablation scoring. History-free inference-time defence.

For T passes, every message-passing edge of every test window is dropped independently with prob p
(its aggregation weight is multiplied by 0; self loops and the scored edge set are untouched). The
final anomaly p-score of an edge is the MIN over passes (low = anomalous). An edge that only looks
benign because a few covering edges dominate its endpoint neighbourhoods scores low in the passes
that drop them. Metrics are at fixed alert budgets (FPR 0.1 %, 1 %) plus AP/AUC; no cutoff needed.

    python Euler/proto_ablate.py --tag F_entente_gcn_s0 --base gcn --plans plan_b1.pt plan_b10.pt \
        --p 0.2 0.5 --T 8
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rona_run as R
from rona_attack import load_model
from loaders import rona_hooks as RH

_orig_attach = RH._attach_trust


def _patched_attach(data, phase, client):
    _orig_attach(data, phase, client)
    p = RH.CFG.get('ablate_p', 0.0)
    if phase == 'test' and p > 0:
        g = torch.Generator().manual_seed(int(RH.CFG.get('ablate_seed', 0)))
        data.trust = [tr.float() * (torch.rand(tr.numel(), generator=g) >= p).float() for tr in data.trust]


RH._attach_trust = _patched_attach


def metrics(p, y):
    a = 1.0 - p
    out = dict(AP=float(average_precision_score(y, a)), AUC=float(roc_auc_score(y, a)))
    ben, mal = p[y == 0], p[y == 1]
    for f in (0.01, 0.001):
        thr = np.quantile(ben, f)
        out['SR@%g' % f] = float((mal > thr).mean())
    return out


def run_pass(args, device, plan, p_abl, seed):
    a, s, times, loader, model, h0 = load_model(args.tag, device)
    if args.base == 'gmedn':
        RH.CFG.update(trust=True, trust_mode='frozen', tau0=0.1, cap=3)
    RH.CFG['ablate_p'], RH.CFG['ablate_seed'] = p_abl, seed
    _, raw = R.evaluate(model, h0, times, s, loader, device, test_inject=plan, return_raw=True)
    return np.asarray(raw['p'], dtype=np.float64), np.asarray(raw['y'], dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--base', choices=['gcn', 'gmedn'], required=True)
    ap.add_argument('--plans', nargs='*', default=[])
    ap.add_argument('--p', type=float, nargs='+', default=[0.2, 0.5])
    ap.add_argument('--T', type=int, default=8)
    ap.add_argument('--cpu', type=int, default=0)
    ap.add_argument('--out', default=None)
    c = ap.parse_args()
    R.set_seed(0)
    device = torch.device('cpu') if c.cpu else torch.device('cuda')
    tagdir = os.path.join(R.OUT_ROOT, c.tag)
    scen = [('clean', None)] + [(n, torch.load(os.path.join(tagdir, n), map_location='cpu')) for n in c.plans]
    res = {}
    for name, plan in scen:
        p0, y = run_pass(c, device, plan, 0.0, 0)
        res[name] = {'base': metrics(p0, y)}
        print(name, 'base', json.dumps({k: round(v, 3) for k, v in res[name]['base'].items()}), flush=True)
        for pa in c.p:
            ps = [run_pass(c, device, plan, pa, 1 + i)[0] for i in range(c.T)]
            m = metrics(np.min(np.stack(ps), axis=0), y)
            res[name]['min_p%g' % pa] = m
            print(name, 'min p=%g T=%d' % (pa, c.T), json.dumps({k: round(v, 3) for k, v in m.items()}), flush=True)
    out = c.out or os.path.join(tagdir, 'proto_ablate_%s.json' % c.base)
    json.dump(res, open(out, 'w'), indent=1)
    print('saved', out)


if __name__ == '__main__':
    main()
