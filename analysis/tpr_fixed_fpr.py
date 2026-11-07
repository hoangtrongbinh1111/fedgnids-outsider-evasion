'''TPR at 0.1% and 1% FPR, AP, FPR and miss rate at the cutoff from replay npz files
(injected edges excluded, same rule as Euler/rona_tpr.py), for the training-sensitivity runs.
    python analysis/tpr_fixed_fpr.py <name> <pattern with {s}> <seeds> [<name> <pattern> <seeds> ...]
e.g. python analysis/tpr_fixed_fpr.py rg-gcn "F_rg_gcn_s{s}/replay_{plan}.npz" 0,1,2
{plan} is replaced by clean, plan_b1 and plan_b10 (with the plan suffix given by --sfx).'''
import os
import sys
import numpy as np
from sklearn.metrics import roc_curve, average_precision_score

R = os.environ.get('RONA_EXPS', 'Exps/rona')


def stats(f):
    z = np.load(f)
    keep = z['inj'] == 0
    y, p = z['y'][keep], z['p'][keep]
    fpr, tpr, _ = roc_curve(y, 1 - p)
    ben = p[y == 0]
    return dict(t01=np.interp(0.001, fpr, tpr), t1=np.interp(0.01, fpr, tpr),
                fpr=float((ben < z['cutoff']).mean()), sr=float((p[y == 1] >= z['cutoff']).mean()),
                ap=average_precision_score(y, 1 - p))


args = sys.argv[1:]
sfx = ''
if args and args[0] == '--sfx':
    sfx, args = args[1], args[2:]
for i in range(0, len(args), 3):
    name, pat, seeds = args[i], args[i + 1], [int(x) for x in args[i + 2].split(',')]
    for plan in ('clean', 'plan_b1' + sfx, 'plan_b10' + sfx):
        rows = []
        for s in seeds:
            f = os.path.join(R, pat.format(s=s, plan=plan))
            if os.path.exists(f):
                rows.append(stats(f))
        if not rows:
            print('%-14s %-26s missing' % (name, plan))
            continue
        m = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        print('%-14s %-26s n=%d  TPR@0.1%% %.2f+-%.2f [%s]  TPR@1%% %.2f+-%.2f  AP %.3f  SR %.1f  FPR %.2f' % (
            name, plan, len(rows), m['t01'].mean(), m['t01'].std(), ' '.join('%.2f' % v for v in m['t01']),
            m['t1'].mean(), m['t1'].std(), m['ap'].mean(), 100 * m['sr'].mean(), 100 * m['fpr'].mean()))
