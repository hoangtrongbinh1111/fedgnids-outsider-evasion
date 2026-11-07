"""Ten-seed head-to-head of GMed-T, anchored GCN + trust and GCN + trust (tau0=0.01) under the strongest attack."""
import json
import os

import numpy as np
from scipy import stats

R = os.environ.get('RONA_EXPS', 'Exps/rona') + '/'

DET = {
    'GMed-T': ('F_entente_gmedn_s%d', {
        'pgd': 'attack_ptfrozen.json', 'ew1': 'attack_ptfrozen_ew1.json',
        'gf': 'attack_ptfrozen_greedy_b10.json', 'gfew1': 'attack_ptfrozen_ew1_greedy_b10.json'}, {
        'clean': 'replay_clean', 'pgd': 'replay_plan_b10_ptfrozen', 'ew1': 'replayew1_plan_b10_ptfrozen_ew1',
        'gf': 'replaygf_plan_b10_ptfrozen_greedy'}),
    'anc GCN+T': ('F_entente_gcnanc_s%d', {
        'pgd': 'attack_ptfrozen.json', 'ew1': 'attack_ptfrozen_ew1.json', 'gf': 'attack_ptfrozen_greedy_b10.json'}, {
        'clean': 'replayanc_clean', 'pgd': 'replayanc_plan_b10_ptfrozen', 'ew1': 'replayancew1_plan_b10_ptfrozen_ew1',
        'gf': 'replayancgf_plan_b10_ptfrozen_greedy'}),
    'GCN+T 0.01': ('F_entente_gcn_s%d', {
        'pgd': 'attack_ptfrozen_t0.01_c3.json', 'ew1': 'attack_ptfrozen_ew1_t0.01_c3.json',
        'gf': 'attack_ptfrozen_t0.01_greedy_b10.json'}, {
        'clean': 'replayt0.01_clean', 'pgd': 'replayt0.01_plan_b10_ptfrozen_t0.01_c3',
        'ew1': 'replayew1t0.01_plan_b10_ptfrozen_ew1_t0.01_c3', 'gf': 'replaygft0.01_plan_b10_ptfrozen_t0.01_greedy'}),
}


def load(tag, name):
    p = os.path.join(R, tag, name)
    return json.load(open(p)) if os.path.exists(p) else None


def tpr_at(y, p, fpr):
    neg = np.sort(p[~y])[::-1]
    k = max(int(np.floor(fpr * len(neg))) - 1, 0)
    return float((p[y] > neg[k]).mean())


def replay_tpr(tag, stem):
    fn = os.path.join(R, tag, stem + '.npz')
    if not os.path.exists(fn):
        return None
    z = np.load(fn)
    keep = ~z['inj']
    y, p = z['y'][keep].astype(bool), -z['p'][keep].astype(float)  # anomaly score: low edge probability
    return tpr_at(y, p, 0.001), tpr_at(y, p, 0.01)


def tint(d):
    d = np.asarray(d, float)
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean() - h, d.mean() + h


res = {}
for name, (pat, J, Z) in DET.items():
    print('==', name)
    res[name] = {}
    for s in range(10):
        tag = pat % s
        js = {k: load(tag, f) for k, f in J.items()}
        js = {k: v for k, v in js.items() if v and 'b10' in v}
        clean = next(iter(js.values()))['clean']
        sr = {k: 100 * v['b10']['SR'] for k, v in js.items()}
        light = max(v for k, v in sr.items() if k in ('pgd', 'gf'))
        heavy = max(sr.values())
        tp = {k: replay_tpr(tag, st) for k, st in Z.items()}
        att = [tp[k] for k in ('pgd', 'gf') if tp.get(k)]
        res[name][s] = dict(clean=100 * clean['SR'], ap=clean['AP'], light=light, heavy=heavy,
                            tclean=tp['clean'], tlight=min(att, key=lambda x: x[0]) if att else None,
                            tew1=tp.get('ew1'), have=sorted(sr))
        r = res[name][s]
        print('s%d clean %.1f AP %.3f | b10 eps.5 worst %.1f | incl eps1 worst %.1f | TPR@0.1%% clean %s light %s ew1 %s | %s' % (
            s, r['clean'], r['ap'], light, heavy,
            None if not r['tclean'] else round(r['tclean'][0], 2),
            None if not r['tlight'] else round(r['tlight'][0], 2),
            None if not r['tew1'] else round(r['tew1'][0], 2), ','.join(r['have'])))
    for k in ('clean', 'light', 'heavy'):
        v = [res[name][s][k] for s in range(10)]
        print('   %-6s miss mean %.1f median %.1f max %.1f' % (k, np.mean(v), np.median(v), max(v)))
    for k, lab in (('tlight', 'TPR@0.1% eps.5 worst'), ('tew1', 'TPR@0.1% eps1'), ('tclean', 'TPR@0.1% clean')):
        v = [res[name][s][k] for s in range(10) if res[name][s][k]]
        if v:
            v = np.array(v)
            print('   %-22s n=%d  0.1%%: %.2f  1%%: %.2f' % (lab, len(v), v[:, 0].mean(), v[:, 1].mean()))

print('\n== paired differences, miss at b=10 (other - GMed-T), seed-level t-interval')
for other in ('anc GCN+T', 'GCN+T 0.01'):
    for k in ('clean', 'light', 'heavy'):
        d = [res[other][s][k] - res['GMed-T'][s][k] for s in range(10)]
        lo, hi = tint(d)
        print('%-11s %-6s mean %+.1f CI %+.1f..%+.1f  GMed-T lower on %d, higher on %d' % (
            other, k, np.mean(d), lo, hi, sum(x > 0 for x in d), sum(x < 0 for x in d)))
    d = [res[other][s]['ap'] - res['GMed-T'][s]['ap'] for s in range(10)]
    lo, hi = tint(d)
    print('%-11s AP     mean %+.3f CI %+.3f..%+.3f' % (other, np.mean(d), lo, hi))
    for k in ('tlight', 'tew1'):
        S = [s for s in range(10) if res[other][s][k] and res['GMed-T'][s][k]]
        if len(S) > 1:
            d = [res[other][s][k][0] - res['GMed-T'][s][k][0] for s in S]
            lo, hi = tint(d)
            print('%-11s %s TPR@0.1%% diff (n=%d) mean %+.2f CI %+.2f..%+.2f' % (other, k, len(S), np.mean(d), lo, hi))
