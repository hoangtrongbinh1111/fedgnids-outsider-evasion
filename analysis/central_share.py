"""Share of false alarms on silos 0+1 and per-silo FPR, federated (F_sub) vs centralized (C_sub)
on the four-silo partition, seeds 0-2 (both) and 0-4 (federated)."""
import os
import numpy as np

ROOT = os.environ.get('RONA_EXPS', 'Exps/rona')


def fa(tag):
    out = []
    for k in range(4):
        f = os.path.join(ROOT, tag, 'replay_c%d_clean.npz' % k)
        if not os.path.exists(f):
            return None
        r = np.load(f)
        ben = ~r['y'] & ~r['inj'].astype(bool)
        fl = r['p'] <= float(r['cutoff'])
        out.append((int((ben & fl).sum()), int(ben.sum())))
    return out


for agg in ('gcn', 'gmedn'):
    for pre, seeds in (('F_sub', range(5)), ('F_sub', range(3)), ('C_sub', range(3))):
        sh, fp = [], []
        for s in seeds:
            v = fa('%s_%s_s%d' % (pre, agg, s))
            if v is None:
                continue
            tot = sum(x[0] for x in v)
            sh.append(100 * (v[0][0] + v[1][0]) / tot)
            fp.append([100 * a / b for a, b in v])
        fp = np.array(fp)
        print('%s %s n=%d small-silo share %.1f (%.1f-%.1f) | FPR mean per silo %s | pooled FPR %.2f' % (
            pre, agg, len(sh), np.mean(sh), min(sh), max(sh), ' '.join('%.1f' % x for x in fp.mean(0)),
            0))
