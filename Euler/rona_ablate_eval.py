'''Offline metrics of rona_ablate.py dumps at a matched benign false-positive rate.
usage: python rona_ablate_eval.py <clean.npz> <attack.npz> [fpr=0.01]
SR = share of malicious edges whose score is above the benign fpr-quantile (missed); injected edges are excluded.'''
import sys

import numpy as np
from sklearn.metrics import average_precision_score


def metrics(p, y, fpr):
    cut = np.quantile(p[~y], fpr)
    return 100 * float((p[y] > cut).mean()), float(average_precision_score(y, 1 - p))


def variants(d):
    k = ~d['inj']
    y = d['y'][k]
    pk = d['pk'][:, k]
    out = {'plain': d['p0'][k]}
    if len(pk):
        out['mean'] = pk.mean(0)
        out['min'] = pk.min(0)
        out['q25'] = np.quantile(pk, 0.25, axis=0)
    return out, y


if __name__ == '__main__':
    fpr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01
    vc, yc = variants(np.load(sys.argv[1]))
    va, ya = variants(np.load(sys.argv[2]))
    print('score   SR_clean  SR_attack  gain   AP_clean  AP_attack   (FPR matched at %.3g)' % fpr)
    for name in vc:
        sc, ac = metrics(vc[name], yc, fpr)
        sa, aa = metrics(va[name], ya, fpr)
        print('%-6s  %7.1f  %9.1f  %5.1f  %8.3f  %9.3f' % (name, sc, sa, sa - sc, ac, aa))
