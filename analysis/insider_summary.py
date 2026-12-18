"""Malicious-client (insider) experiments on OpTC, K = 3, seeds 0-2 (see make_queue_ins.py).

For each training configuration and detector: missed malicious edges (SR, %) at the detector's own
validation cutoff without and with the test trigger, AP and TPR at 0.1% FPR (strict rank, injected
edges excluded), for GMed-T also with pooled trust that counts the insider's fabricated edges
(--familiar 1), and SR under PGD covering edges (b = 1, 10) on top of the backdoored model.
Paired seed-level t-intervals against the reference without insider (F_fg_*).
"""
import json
import os

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score

R = os.environ.get('RONA_EXPS', 'Exps/rona')
SEEDS = [0, 1, 2]
TRIG = 'insider_c0_trigger_from_plans'
CONF = [('no insider', 'F_fg'), ('median server, no insider', 'F_fgm'), ('data poisoning', 'F_insd'),
        ('data + scaled update', 'F_ins10'), ('data + scaled, median server', 'F_ins10m')]


def tpr_at(y, a, fpr):
    neg = np.sort(a[~y])[::-1]
    k = max(int(np.floor(fpr * len(neg))) - 1, 0)
    return float((a[y] > neg[k]).mean())


def rep(tag, prefix, plan):
    f = os.path.join(R, tag, '%s_%s.npz' % (prefix, plan))
    if not os.path.exists(f):
        return None
    z = np.load(f)
    keep = ~z['inj'].astype(bool)
    y, p = z['y'][keep].astype(bool), z['p'][keep].astype(float)
    flag = p <= z['cutoff']
    inj = z['inj'].astype(bool)
    return dict(SR=100 * float(1 - flag[y].mean()), FPR=100 * float(flag[~y].mean()),
                AP=float(average_precision_score(y, -p)), T01=tpr_at(y, -p, 0.001),
                flag_inj=100 * float((z['p'][inj] <= z['cutoff']).mean()) if inj.any() else None)


def js(tag, name):
    f = os.path.join(R, tag, name)
    return json.load(open(f)) if os.path.exists(f) else None


def tint(d):
    d = np.asarray(d, float)
    if len(d) < 2:
        return float('nan'), float('nan')
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean() - h, d.mean() + h


def fmt(v):
    return '  --  ' if v is None else '%6.1f' % v


out = {}
for agg in ('gcn', 'gmedn'):
    print('\n==', 'ENTENTE-GCN' if agg == 'gcn' else 'GMed-T (gmedn + frozen plug-in trust)')
    print('%-30s %-6s %22s %22s %16s %16s %14s' % ('config', 'trust', 'SR clean (per seed)', 'SR trigger', 'AP cl/trig',
                                                   'T@.1% cl/trig', 'PGD b1/b10'))
    pre_list = [('per-silo', 'replayins')] + ([('pooled', 'replayinsfam')] if agg == 'gmedn' else [])
    for lab, pre in CONF:
        for tlab, prefix in pre_list:
            rows = {s: (rep('%s_%s_s%d' % (pre, agg, s), prefix, 'clean'),
                        rep('%s_%s_s%d' % (pre, agg, s), prefix, TRIG)) for s in SEEDS}
            have = [s for s in SEEDS if rows[s][0] and rows[s][1]]
            if not have:
                continue
            c = [rows[s][0] for s in have]
            t = [rows[s][1] for s in have]
            atk = [js('%s_%s_s%d' % (pre, agg, s), 'attack_ptfrozen.json' if agg == 'gmedn' else 'attack.json')
                   for s in have] if tlab == 'per-silo' else []
            atk = [a for a in atk if a]
            pgd = ('%5.1f/%5.1f' % (100 * np.mean([a['b1']['SR'] for a in atk]), 100 * np.mean([a['b10']['SR'] for a in atk]))
                   if atk else '   --')
            print('%-30s %-6s %6.1f (%s) %6.1f (%s) %7.3f/%.3f %7.2f/%.2f %14s  n=%d' % (
                lab, tlab, np.mean([x['SR'] for x in c]), '/'.join('%.0f' % x['SR'] for x in c),
                np.mean([x['SR'] for x in t]), '/'.join('%.0f' % x['SR'] for x in t),
                np.mean([x['AP'] for x in c]), np.mean([x['AP'] for x in t]),
                np.mean([x['T01'] for x in c]), np.mean([x['T01'] for x in t]), pgd, len(have)))
            out[agg, pre, tlab] = dict(seeds=have, clean=c, trigger=t,
                                       pgd=[{k: a[k]['SR'] for k in ('clean', 'b1', 'b10')} for a in atk])
            print('%-30s %-6s trigger edges flagged %s %%, FPR clean %.2f %%' % (
                '', '', '/'.join('%.0f' % x['flag_inj'] for x in t), np.mean([x['FPR'] for x in c])))

print('\n== paired differences in SR with trigger vs the reference without insider (F_fg), points')
for agg in ('gcn', 'gmedn'):
    for pre in ('F_insd', 'F_ins10', 'F_ins10m'):
        for tlab in ('per-silo', 'pooled'):
            a, b = out.get((agg, pre, tlab)), out.get((agg, 'F_fg', tlab))
            if not a or not b:
                continue
            S = [s for s in a['seeds'] if s in b['seeds']]
            d = [a['trigger'][a['seeds'].index(s)]['SR'] - b['trigger'][b['seeds'].index(s)]['SR'] for s in S]
            lo, hi = tint(d)
            print('%-6s %-9s %-8s n=%d mean %+.1f CI %+.1f..%+.1f per seed %s' % (
                agg, pre, tlab, len(S), np.mean(d), lo, hi, ' '.join('%+.1f' % x for x in d)))
print('\n== GMed-T minus ENTENTE-GCN, SR with trigger, per-silo trust')
for pre in ('F_fg', 'F_insd', 'F_ins10', 'F_ins10m'):
    a, b = out.get(('gmedn', pre, 'per-silo')), out.get(('gcn', pre, 'per-silo'))
    if a and b:
        S = [s for s in a['seeds'] if s in b['seeds']]
        d = [a['trigger'][a['seeds'].index(s)]['SR'] - b['trigger'][b['seeds'].index(s)]['SR'] for s in S]
        lo, hi = tint(d)
        print('%-9s n=%d mean %+.1f CI %+.1f..%+.1f' % (pre, len(S), np.mean(d), lo, hi))
