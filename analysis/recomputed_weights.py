"""Attacks re-optimized with weights recomputed after injection (attack*_rw.json),
anchored GCN without trust, gradient-free checks. python analysis/recomputed_weights.py"""
import json
import os
import statistics as st

import numpy as np
from scipy import stats

R = os.environ.get('RONA_EXPS', 'Exps/rona') + '/'


def load(tag, name):
    p = os.path.join(R, tag, name)
    return json.load(open(p)) if os.path.exists(p) else None


def tint(diffs):
    d = np.asarray(diffs, float)
    n = len(d)
    if n < 2:
        return (float('nan'),) * 2
    h = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return d.mean() - h, d.mean() + h


rows = {}
for det, tag, name in (('gmedn', 'F_entente_gmedn_s%d', 'attack_ptfrozen_rw.json'),
                       ('gcn', 'F_entente_gcn_s%d', 'attack_rw.json'),
                       ('gmedn_orig', 'F_entente_gmedn_s%d', 'attack_ptfrozen.json'),
                       ('gcn_orig', 'F_entente_gcn_s%d', 'attack.json')):
    for s in range(10):
        d = load(tag % s, name)
        if not d:
            continue
        for k in ('clean', 'b1', 'b10'):
            if k in d:
                rows.setdefault((det, k), {})[s] = d[k]
print('seeds with rw results:', sorted(rows.get(('gmedn', 'b10'), {})), sorted(rows.get(('gcn', 'b10'), {})))
for det in ('gmedn', 'gcn', 'gmedn_orig', 'gcn_orig'):
    for k in ('clean', 'b1', 'b10'):
        r = rows.get((det, k), {})
        if not r:
            continue
        sr = [100 * v['SR'] for v in r.values()]
        ap = [v['AP'] for v in r.values()]
        fl = [100 * v.get('inj_flag_rate', 0) for v in r.values()]
        st_ = [100 * v.get('SR_stealthy', 0) for v in r.values()]
        print('%-11s %-5s n=%d SR %.1f+-%.1f AP %.3f flag %.1f SRst %.1f  per-seed %s' % (
            det, k, len(sr), st.mean(sr), np.std(sr), st.mean(ap), st.mean(fl), st.mean(st_),
            [round(x, 1) for x in sr]))
# paired contrasts on the seeds that have both rw detectors
for k in ('b1', 'b10'):
    g, c = rows.get(('gmedn', k), {}), rows.get(('gcn', k), {})
    cl = rows.get(('gmedn', 'clean'), {})
    common = sorted(set(g) & set(c))
    if common:
        gap = [100 * (c[s]['SR'] - g[s]['SR']) for s in common]
        print('GCN-GMedT rw %s: n=%d mean %.1f CI %s seeds+ %d' % (k, len(common), np.mean(gap),
              tuple(round(x, 1) for x in tint(gap)), sum(x > 0 for x in gap)))
    sg = sorted(set(g) & set(cl))
    if sg:
        rise = [100 * (g[s]['SR'] - cl[s]['SR']) for s in sg]
        print('GMedT rw %s - clean: n=%d mean %.1f CI %s up %d down %d' % (k, len(sg), np.mean(rise),
              tuple(round(x, 1) for x in tint(rise)), sum(x > 0.05 for x in rise), sum(x < -0.05 for x in rise)))
# anchored GCN without trust
for s in range(3):
    d = load('F_entente_gcnanc_s%d' % s, 'attack.json')
    if d:
        print('anchored GCN no trust s%d' % s, {k: (round(100 * v['SR'], 1), round(v['AP'], 3), round(100 * v['FPR'], 2)) for k, v in d.items()})
# gradient-free checks
for s in range(10):
    for name in ('attack_ptfrozen_greedy.json', 'attack_ptfrozen_ew1_greedy.json'):
        d = load('F_entente_gmedn_s%d' % s, name)
        if d:
            print('GF gmedn s%d %s' % (s, name), {k: round(100 * v['SR'], 1) for k, v in d.items()})
    d = load('F_entente_gmedn_s%d' % s, 'attack_ptfrozen_ew1.json')
    if d:
        print('PGD ew1 gmedn s%d' % s, {k: round(100 * v['SR'], 1) for k, v in d.items() if k in ('clean', 'b1', 'b10')},
              'AP', {k: round(v['AP'], 3) for k, v in d.items() if k in ('clean', 'b10')})
