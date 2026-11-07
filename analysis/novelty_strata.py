'''Flag and miss rates by stratum on saved replays (no new model runs).

For ENTENTE-GCN and GMed-T on OpTC seeds 0-9 it reports
  * flag rates of benign test edges that were never seen in train+val (hist == 0) versus seen ones,
    i.e. whether GMed-T behaves like a novelty detector on benign traffic;
  * miss rates of malicious edges split by their event weight in the released preprocessing
    (weight 0 in windows whose counts are all equal, versus positive weight);
  * the same split under the b=10 attack plans.
Edge weights come from the full-graph test cache; edges are joined on (t, src, dst).

    python analysis/novelty_strata.py   (run from the repository root)
'''
import json
import os
import sys

import numpy as np
import torch
sys.path.insert(0, 'Euler')

R = 'Exps/rona'
CACHE = 'data/rona_cache/test_acb5e852ddaa3954.pt'   # full-graph test windows (112,562 edges)


def weights():
    d = torch.load(CACHE)
    w = {}
    for t in range(d.T):
        ei, ew = d.eis[t], d.ews[t]
        for s, ds, x in zip(ei[0].tolist(), ei[1].tolist(), ew.tolist()):
            w[(t, s, ds)] = x
    return w


def stats(f, W):
    z = np.load(f)
    p, y, inj, hist, cut = z['p'], z['y'].astype(bool), z['inj'].astype(bool), z['hist'], float(z['cutoff'])
    flag = p <= cut
    ben = ~y & ~inj
    w0 = np.array([W.get((int(t), int(s), int(d)), np.nan) == 0 for t, s, d in zip(z['t'], z['src'], z['dst'])])
    mal = y & ~inj
    out = {
        'FPR': flag[ben].mean(),
        'FPR_unseen': flag[ben & (hist == 0)].mean(), 'n_unseen': int((ben & (hist == 0)).sum()),
        'FPR_seen': flag[ben & (hist > 0)].mean(),
        'share_alerts_unseen': (flag & ben & (hist == 0)).sum() / max(1, (flag & ben).sum()),
        'SR': 1 - flag[mal].mean(),
        'SR_w0': 1 - flag[mal & w0].mean(), 'n_w0': int((mal & w0).sum()),
        'SR_wpos': 1 - flag[mal & ~w0].mean(), 'n_wpos': int((mal & ~w0).sum()),
        'flag_inj': flag[inj].mean() if inj.any() else float('nan'),
    }
    return {k: float(v) for k, v in out.items()}


def main():
    W = weights()
    runs = {'GCN': ('F_entente_gcn_s%d', 'replay_clean.npz', 'replay_plan_b10.npz'),
            'GMed-T': ('F_entente_gmedn_s%d', 'replay_clean.npz', 'replay_plan_b10_ptfrozen.npz')}
    res = {}
    for name, (tag, fc, fa) in runs.items():
        for s in range(10):
            for cond, fn in (('clean', fc), ('b10', fa)):
                f = os.path.join(R, tag % s, fn)
                if os.path.exists(f):
                    res['%s|%d|%s' % (name, s, cond)] = stats(f, W)
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'novelty_strata.json'), 'w'), indent=1)
    keys = ['FPR', 'FPR_unseen', 'FPR_seen', 'share_alerts_unseen', 'SR', 'SR_w0', 'SR_wpos', 'flag_inj']
    for name in runs:
        for cond in ('clean', 'b10'):
            rows = [v for k, v in res.items() if k.startswith(name + '|') and k.endswith('|' + cond)]
            if not rows:
                continue
            m = {k: np.mean([r[k] for r in rows]) for k in keys}
            print('%-7s %-5s n=%d ' % (name, cond, len(rows)) + ' '.join('%s=%.3f' % (k, m[k]) for k in keys))
    one = next(iter(res.values()))
    print('n_unseen benign', one['n_unseen'], 'n_w0', one['n_w0'], 'n_wpos', one['n_wpos'])


if __name__ == '__main__':
    sys.exit(main())
