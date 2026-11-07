"""Does per-silo frozen trust lose anything against trust built from pooled logs?

Frozen trust depends only on how often a host pair was seen before the baseline freeze, capped at
kappa = 3. For every host pair that a silo scores in the OpTC test period, compare the history count
in that silo's own logs (replay_c{k}_clean.npz) with the count in the pooled logs of all silos
(replay_all_clean.npz), both from F_sub_gmedn_s0 (K = 4 subnet partition)."""
import os
import sys

import numpy as np

ROOT = os.path.join(os.environ.get('RONA_EXPS', 'Exps/rona'), 'F_sub_gmedn_s0')
CAP = 3


def pairs(r):
    """host pair -> (history count, ever malicious) over the test edges of one replay"""
    out = {}
    for s, d, h, y in zip(r['src'], r['dst'], r['hist'], r['y']):
        k = (int(s), int(d))
        h0, y0 = out.get(k, (int(h), False))
        out[k] = (max(h0, int(h)), y0 or bool(y))
    return out


if __name__ == '__main__':
    tag = sys.argv[1] if len(sys.argv) > 1 else 'clean'
    g = pairs(np.load(os.path.join(ROOT, 'replay_all_%s.npz' % tag)))
    print('pooled: %d host pairs' % len(g))
    for k in range(4):
        r = np.load(os.path.join(ROOT, 'replay_c%d_%s.npz' % (k, tag)))
        s = pairs(r)
        both = [p for p in s if p in g]
        hs = np.array([s[p][0] for p in both])
        hg = np.array([g[p][0] for p in both])
        same_trust = np.minimum(hs, CAP) == np.minimum(hg, CAP)
        mal = np.array([s[p][1] for p in both])
        ben = ~r['y'] & ~r['inj'].astype(bool)
        print('silo %d: %d pairs, %d matched (%.1f%%) | same capped history %.2f%% | '
              'silo count < pooled %d | malicious pairs %d, never seen in silo %.1f%% / pooled %.1f%% | '
              'benign test edges %d, never seen %.1f%%' % (
                  k, len(s), len(both), 100 * len(both) / len(s), 100 * same_trust.mean(),
                  int((hs < hg).sum()), int(mal.sum()),
                  100 * (hs[mal] == 0).mean() if mal.any() else float('nan'),
                  100 * (hg[mal] == 0).mean() if mal.any() else float('nan'),
                  int(ben.sum()), 100 * (r['hist'][ben] == 0).mean()))
