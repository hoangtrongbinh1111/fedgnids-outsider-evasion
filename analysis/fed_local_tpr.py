"""Federated vs local-only detector on silo 3 at the same false-positive rate.

Silo 3 logs every malicious edge of the K = 4 subnet partition. FPR at each model's own validation
cutoff mixes ranking quality with cutoff choice, so this compares TPR at a fixed FPR on silo 3's
benign test edges (threshold on the model's own scores, injected edges excluded), clean and under the
white-box attack on that model (plan_b{1,10}[_ptfrozen]_c3)."""
import os

import numpy as np

ROOT = os.environ.get('RONA_EXPS', 'Exps/rona')
AGGS = {'gcn': '', 'gmedn': '_ptfrozen'}
FPRS = (0.01, 0.001)


def tpr_at(f, fpr):
    r = np.load(f)
    keep = ~r['inj'].astype(bool)
    p, y = r['p'][keep], r['y'][keep]
    thr = np.quantile(p[~y], fpr)
    return float((p[y] <= thr).mean())


if __name__ == '__main__':
    for agg, pt in AGGS.items():
        print('\n== %s: TPR at FPR %s on silo 3, clean / b1 / b10' % (agg, ' and '.join(map(str, FPRS))))
        acc = {}
        for kind, pre in (('fed', 'F_sub'), ('local', 'L_sub3')):
            for s in range(3):
                d = os.path.join(ROOT, '%s_%s_s%d' % (pre, agg, s))
                fs = [os.path.join(d, 'replay_c3_%s.npz' % n)
                      for n in ('clean', 'plan_b1%s_c3' % pt, 'plan_b10%s_c3' % pt)]
                if not all(os.path.exists(f) for f in fs):
                    print('  %-5s s%d  --' % (kind, s))
                    continue
                v = [[tpr_at(f, q) for f in fs] for q in FPRS]
                acc.setdefault(kind, []).append(v)
                print('  %-5s s%d ' % (kind, s) + ' | '.join(
                    'FPR %g: %s' % (q, ' '.join('%.2f' % x for x in row)) for q, row in zip(FPRS, v)))
        for kind, v in acc.items():
            m = np.mean(v, axis=0)
            print('  %-5s mean (n=%d) ' % (kind, len(v)) + ' | '.join(
                'FPR %g: %s' % (q, ' '.join('%.2f' % x for x in row)) for q, row in zip(FPRS, m)))
