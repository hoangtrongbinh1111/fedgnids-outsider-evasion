'''Offline eval of rona_pool_dump.py dumps: per-model, pool-mean/logit/min, random-model scoring at matched FPR.'''
import sys, numpy as np
from sklearn.metrics import average_precision_score
import os
D = os.environ.get('POOL_DUMP', 'Exps/rona/_pool/dump_s%d.npz')
seeds = [int(x) for x in sys.argv[1].split(',')] if len(sys.argv) > 1 else list(range(10))
fpr = 0.01
def load(nm):
    P, y = [], None
    for s in seeds:
        d = np.load(D % s); k = ~d[nm + '_inj']; P.append(d[nm + '_p0'][k]); yy = d[nm + '_y'][k]
        assert y is None or (y == yy).all(); y = yy
    return np.stack(P), y
def met(p, y):
    cut = np.quantile(p[~y], fpr); return 100 * float((p[y] > cut).mean()), float(average_precision_score(y, 1 - p))
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
rng = np.random.default_rng(0)
def calib(P, y):
    # per-model percentile of the benign (non-injected) score distribution -> comparable scale across models
    out = np.empty_like(P)
    for i in range(len(P)):
        b = np.sort(P[i][~y]); out[i] = np.searchsorted(b, P[i]) / len(b)
    return out
def variants(P, y):
    n = P.shape[1]; v = {}
    P0 = P; P = calib(P, y)
    v['mean_rank'] = P.mean(0); v['min_rank'] = P.min(0)
    P = P0
    for i, s in enumerate(seeds): v['m%d' % s] = P[i]
    v['mean_p'] = P.mean(0); v['mean_logit'] = lg(P).mean(0); v['min'] = P.min(0)
    R_ = calib(P, y)
    v['rand_edge'] = R_[rng.integers(0, len(seeds), n), np.arange(n)]
    for B in (1000, 5000):
        ch = rng.integers(0, len(seeds), (n + B - 1) // B).repeat(B)[:n]; v['rand_blk%d' % B] = R_[ch, np.arange(n)]
    return v
for att in sys.argv[2:] if len(sys.argv) > 2 else ['s0b1', 's0b10', 'ownb1']:
    Pc, yc = load('clean'); Pa, ya = load(att)
    vc, va = variants(Pc, yc), variants(Pa, ya)
    print('== attacked with', att, '(n benign %d, mal %d)' % ((~yc).sum(), yc.sum()))
    print('%-12s %8s %8s %8s %8s' % ('scorer', 'SRclean', 'SRatt', 'APclean', 'APatt'))
    for k in vc:
        (a, b), (c, d) = met(vc[k], yc), met(va[k], ya)
        print('%-12s %8.1f %8.1f %8.3f %8.3f' % (k, a, c, b, d))
