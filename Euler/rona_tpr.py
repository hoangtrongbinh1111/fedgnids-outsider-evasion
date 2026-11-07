'''TPR at fixed FPR (0.1%, 1%) and FPR at the cutoff from replay npz files (injected edges
excluded), for the adversarial-training and GAT baselines.  python Euler/rona_tpr.py'''
import os
import numpy as np
from sklearn.metrics import roc_curve, average_precision_score

R = './Exps/rona'
RUNS = [('AT l=0.1', 'F_entente_gcnatl01_s%d', 'replay', [0, 1, 2]),
        ('GATn', 'F_entente_gatn_s%d', 'replay', [0, 1, 2]),
        ('GATn+trust', 'F_entente_gatn_s%d', 'replaypt', [0, 1, 2]),
        ('GAT', 'F_entente_gat_s%d', 'replay', [0]),
        ('AT l=0.3', 'F_entente_gcnatl03_s%d', 'replay', [0]),
        ('AT l=1', 'F_entente_gcnat_s%d', 'replay', [0])]


def stats(f):
    z = np.load(f)
    keep = z['inj'] == 0
    y, p = z['y'][keep], z['p'][keep]
    fpr, tpr, _ = roc_curve(y, 1 - p)
    ben = p[y == 0]
    return dict(t01=np.interp(0.001, fpr, tpr), t1=np.interp(0.01, fpr, tpr),
                fpr=float((ben < z['cutoff']).mean()), sr=float((p[y == 1] >= z['cutoff']).mean()),
                ap=average_precision_score(y, 1 - p),
                flag=float((z['p'][z['inj'] == 1] < z['cutoff']).mean()) if z['inj'].sum() else 0.)


for name, pat, pre, seeds in RUNS:
    for plan in ('clean', 'plan_b1', 'plan_b10'):
        rows = []
        for s in seeds:
            tag = pat % s
            sfx = '_ptfrozen' if pre == 'replaypt' and plan != 'clean' else ''
            f = os.path.join(R, tag, '%s_%s%s.npz' % (pre, plan, sfx))
            if os.path.exists(f):
                rows.append(stats(f))
        if not rows:
            print(name, plan, 'missing'); continue
        m = {k: (np.mean([r[k] for r in rows]), np.std([r[k] for r in rows])) for k in rows[0]}
        print('%-11s %-8s n=%d AP %.3f±%.3f SR %.1f±%.1f FPR %.2f TPR@.1%% %.2f±%.2f TPR@1%% %.2f±%.2f flag %.1f' % (
            name, plan, len(rows), *m['ap'], 100 * m['sr'][0], 100 * m['sr'][1], 100 * m['fpr'][0],
            *m['t01'], *m['t1'], 100 * m['flag'][0]), ' per-seed SR', [round(100 * r['sr'], 1) for r in rows])
