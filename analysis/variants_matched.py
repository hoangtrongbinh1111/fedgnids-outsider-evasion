"""Matched comparison of the defense variants over ten seeds, from one replay of each plan,
including GMed-T at tau0 = 0.01 (same checkpoints as GMed-T, lower trust floor).

Light: eps=0.5, heavy: eps=1, both at b=10. "worst" picks per seed the attack (PGD or gradient-free)
with the higher miss rate at the detector's own cutoff."""
import os

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score

R = os.environ.get('RONA_EXPS', 'Exps/rona') + '/'
DET = [
    ('GCN + trust, $\\tau_0=0.01$', 'F_entente_gcn_s%d', {
        'clean': ['replayt0.01_clean'],
        'light': ['replayt0.01_plan_b10_ptfrozen_t0.01_c3', 'replaygft0.01_plan_b10_ptfrozen_t0.01_greedy'],
        'heavy': ['replayew1t0.01_plan_b10_ptfrozen_ew1_t0.01_c3', 'replaygfew1t0.01_plan_b10_ptfrozen_ew1_t0.01_greedy']}),
    ('Anchored GCN + trust', 'F_entente_gcnanc_s%d', {
        'clean': ['replayanc_clean'],
        'light': ['replayanc_plan_b10_ptfrozen', 'replayancgf_plan_b10_ptfrozen_greedy'],
        'heavy': ['replayancew1_plan_b10_ptfrozen_ew1', 'replayancgfew1_plan_b10_ptfrozen_ew1_greedy']}),
    ('\\ours{}', 'F_entente_gmedn_s%d', {
        'clean': ['replay_clean'],
        'light': ['replay_plan_b10_ptfrozen', 'replaygf_plan_b10_ptfrozen_greedy'],
        'heavy': ['replayew1_plan_b10_ptfrozen_ew1', 'replaygfew1_plan_b10_ptfrozen_ew1_greedy']}),
    ('\\ours{}, $\\tau_0=0.01$', 'F_entente_gmedn_s%d', {
        'clean': ['replayt0.01_clean'],
        'light': ['replayt0.01_plan_b10_ptfrozen_t0.01_c3', 'replaygft0.01_plan_b10_ptfrozen_t0.01_greedy'],
        'heavy': ['replayew1t0.01_plan_b10_ptfrozen_ew1_t0.01_c3', 'replaygfew1t0.01_plan_b10_ptfrozen_ew1_t0.01_greedy']}),
]
COND = ('clean', 'light', 'heavy')


def tpr_at(y, a, fpr):
    neg = np.sort(a[~y])[::-1]
    k = max(int(np.floor(fpr * len(neg))) - 1, 0)
    return float((a[y] > neg[k]).mean())


def metrics(fn):
    z = np.load(fn)
    keep = ~z['inj'].astype(bool)
    y, p = z['y'][keep].astype(bool), z['p'][keep].astype(float)
    a = -p  # anomaly score: low edge probability
    return dict(SR=100 * float((p[y] > z['cutoff']).mean()), FPR=100 * float((p[~y] <= z['cutoff']).mean()),
                AP=float(average_precision_score(y, a)), t1=tpr_at(y, a, 0.001), t10=tpr_at(y, a, 0.01))


def tint(d):
    d = np.asarray(d, float)
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean() - h, d.mean() + h


M = {}
missing = []
for name, pat, conds in DET:
    for s in range(10):
        for c in COND:
            got = []
            for st in conds[c]:
                fn = os.path.join(R, pat % s, st + '.npz')
                if os.path.exists(fn):
                    got.append(metrics(fn))
                else:
                    missing.append(fn)
            if got:
                M[name, s, c] = max(got, key=lambda m: m['SR'])
print('missing replays:', len(missing))
for fn in missing:
    print('  ', fn)

print('\n== means over seeds (SR %, AP, TPR@0.1%, TPR@1%, FPR %)')
for name, _, _ in DET:
    row = []
    for c in COND:
        v = [M[name, s, c] for s in range(10) if (name, s, c) in M]
        row.append('%s n=%d SR %.1f AP %.3f .1%% %.2f 1%% %.2f FPR %.2f' % (
            c, len(v), np.mean([m['SR'] for m in v]), np.mean([m['AP'] for m in v]),
            np.mean([m['t1'] for m in v]), np.mean([m['t10'] for m in v]), np.mean([m['FPR'] for m in v])))
    print(name, '\n   ' + '\n   '.join(row))

print('\n== paired vs GMed-T (other - GMed-T), seed-level t-interval')
ref = DET[2][0]
for name, _, _ in DET[:2] + DET[3:]:
    for c in COND:
        for k in ('SR', 'AP', 't1'):
            S = [s for s in range(10) if (name, s, c) in M and (ref, s, c) in M]
            d = [M[name, s, c][k] - M[ref, s, c][k] for s in S]
            lo, hi = tint(d)
            print('%-26s %-5s %-3s n=%d mean %+.3f CI %+.3f..%+.3f  other>ref on %d, < on %d' % (
                name, c, k, len(S), np.mean(d), lo, hi, sum(x > 0 for x in d), sum(x < 0 for x in d)))

print('\n== LaTeX rows (means)')
for name, _, _ in DET:
    cells = []
    for c in COND:
        v = [M[name, s, c] for s in range(10) if (name, s, c) in M]
        cells += ['$%.1f$' % np.mean([m['SR'] for m in v]), '$%.3f$' % np.mean([m['AP'] for m in v]),
                  '$%.2f$' % np.mean([m['t1'] for m in v]), '$%.2f$' % np.mean([m['t10'] for m in v])]
    print(name + ' & ' + ' & '.join(c.replace('0.', '.', 1) if c.startswith('$0.') else c for c in cells) + ' \\\\')
print('\n== per-seed SR / TPR@0.1%')
for name, _, _ in DET:
    for s in range(10):
        print(name, s, ' & '.join('$%.1f$ / $%.2f$' % (M[name, s, c]['SR'], M[name, s, c]['t1']) if (name, s, c) in M else '--' for c in COND))

print('\n== LaTeX per-seed rows')


def f2(x):
    return ('%.2f' % x).replace('0.', '.', 1) if x < 1 else '%.2f' % x


for name, _, _ in DET:
    for s in range(10):
        head = ('\\multirow{10}{*}{%s}' % name) if s == 0 else ''
        cells = ['$%.1f$ / $%s$' % (M[name, s, c]['SR'], f2(M[name, s, c]['t1'])) for c in COND]
        print('%s & %d & %s \\' % (head, s, ' & '.join(cells)))
    print('\\midrule')
