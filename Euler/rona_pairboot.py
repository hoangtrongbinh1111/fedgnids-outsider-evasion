'''
Cluster bootstrap over malicious host pairs for replayed plans.

The malicious edges of OpTC come from a few host pairs, so edges of one pair are not independent.
For every training seed the replay file holds the per-edge scores of one plan. The same resample of
host pairs is applied to all seeds, so the interval reflects the spread over the malicious pairs
(with the seed-to-seed mean taken inside each resample).

    python Euler/rona_pairboot.py --prefix replayrf --plan plan_b1 --seeds 0 1 2 3 4 5 6 7 8 9
'''
import argparse
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='Exps/rona')
ap.add_argument('--model', default='F_entente_gcn_s%d')
ap.add_argument('--prefix', default='replayrf')
ap.add_argument('--plan', nargs='+', required=True, help='plan names, e.g. plan_b1 plan_b1_rf0.15')
ap.add_argument('--seeds', type=int, nargs='+', default=list(range(10)))
ap.add_argument('--boot', type=int, default=2000)
c = ap.parse_args()
rng = np.random.default_rng(0)


def load(seed, plan):
    f = os.path.join(c.root, c.model % seed, '%s_%s.npz' % (c.prefix, plan))
    if not os.path.exists(f):
        return None
    z = np.load(f)
    keep = z['inj'] == 0
    y = z['y'][keep].astype(bool)
    flag = (z['p'][keep] <= z['cutoff'])[y]
    n = int(z['src'].max()) + 1
    pair = (z['src'][keep].astype(np.int64) * (n + 1) + z['dst'][keep])[y]
    return flag, pair


for plan in c.plan:
    data = [load(s, plan) for s in c.seeds]
    data = [d for d in data if d is not None]
    if not data:
        print(plan, 'no files')
        continue
    pairs = np.unique(np.concatenate([d[1] for d in data]))
    # per seed and pair: number of malicious edges and number missed
    tot = np.zeros((len(data), len(pairs)))
    miss = np.zeros((len(data), len(pairs)))
    for i, (flag, pair) in enumerate(data):
        idx = np.searchsorted(pairs, pair)
        np.add.at(tot[i], idx, 1)
        np.add.at(miss[i], idx, ~flag)
    point = 100 * np.mean(miss.sum(1) / tot.sum(1))
    boots = []
    for _ in range(c.boot):
        pick = rng.integers(0, len(pairs), len(pairs))
        boots.append(100 * np.mean(miss[:, pick].sum(1) / np.maximum(tot[:, pick].sum(1), 1)))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print('%-22s seeds %2d  pairs %2d  missed %.1f%%  95%% CI over pairs [%.1f, %.1f]' % (plan, len(data), len(pairs), point, lo, hi))
