'''
BUSY-VICTIM variant (additive): victims chosen among hosts with history in-degree >= min_nv. Semi-synthetic lateral-movement campaigns on OpTC (review experiment: does the attack/defense
evidence depend on the single recorded red-team campaign?).

The real red-team edges are removed from the OpTC test period (rona_hooks._synthesize), and a
synthetic campaign is inserted: `--sources` random internal hosts that are active as sources in
the test period act as compromised hosts, and `--pairs` (source, target) pairs are drawn with
targets stratified by in-degree (equal numbers of targets whose median benign in-degree over the windows in which they are
active is zero, at most the median of the positive values, or above it). Each
pair is never seen in the train+val history and is active in `--length` consecutive test windows
starting at a random window in which the target is active. Edge weight 0.5 (a single
connection attempt, like 93.8% of OpTC test edges).
Writes Exps/plans/optc_synth_c<seed>.pt = {'edges': {t: 2 x m}, 'ew': 0.5, 'remove_real': True,
'meta': [{'src', 'dst', 't0', 'median_indeg', 'stratum'}]}.

    python Euler/rona_make_synth_optc.py --seed 0
'''
import argparse
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rona_run as R  # noqa: E402
from loaders import rona_hooks as RH  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3])
    ap.add_argument('--victims', type=int, default=25)
    ap.add_argument('--ppv', type=int, default=2, help='pairs per victim (distinct sources)')
    ap.add_argument('--sources', type=int, default=40)
    ap.add_argument('--length', type=int, default=8)
    ap.add_argument('--only', nargs='+', default=None)
    ap.add_argument('--relax', action='store_true', help='victims: any host (not only internal) active >=1 window; for sparse in-degree strata')
    c = ap.parse_args()
    STRATA = {'s0': (0, 0), 's1': (1, 1), 's23': (2, 3), 's410': (4, 10), 's1150': (11, 50), 's51': (51, 10 ** 9), 'smid': (1, 50)}
    a = R.get_args(['--tag', 'X_synth_gen', '--fed', 'Momentum', '--agg', 'gcn'])
    s, times, loader, _ = R.build_env(a)
    RH.CFG['synth'] = None
    for ph in ('train', 'val'):
        loader(**R.data_kwargs(times, ph, 'All', s.mc))
    hist = RH.HISTORY['All']
    seen = set(hist['train']) | set(hist['val'])
    te = loader(**R.data_kwargs(times, 'test', 'All', s.mc))
    n = te.num_nodes
    sizes = Counter(s.mc.values())
    internal = max(sizes, key=sizes.get)
    is_int = lambda v: s.mc.get(int(v)) == internal  # noqa: E731
    real_mal = set()
    alive, out_active = defaultdict(list), set()
    for t in range(te.T):
        ei = te.eis[t]
        y = te.ys[t] > 0
        real_mal |= set(ei[0][y].tolist()) | set(ei[1][y].tolist())
        ben = ei[:, ~y]
        out_active |= set(ben[0].tolist())
        for v in set(ben[0].tolist()) | set(ben[1].tolist()):
            alive[v].append(t)
    hin = defaultdict(set)
    for k in seen:
        u, v = divmod(int(k), n)
        if u != v:
            hin[v].add(u)
    nv = {v: len(x) for v, x in hin.items()}
    src_pool = sorted(v for v in out_active if is_int(v) and v not in real_mal)
    cand_all = sorted(v for v in alive if (c.relax or is_int(v)) and v not in real_mal and len(alive[v]) >= (1 if c.relax else c.length))
    os.makedirs('./Exps/plans', exist_ok=True)
    for name, (lo, hi) in STRATA.items():
        if c.only and name not in c.only:
            continue
        pool0 = [v for v in cand_all if lo <= nv.get(v, 0) <= hi]
        print('stratum', name, 'eligible victims', len(pool0))
        for sd in c.seeds:
            rng = np.random.RandomState(7000 + 100 * sd + lo)
            sources = [int(x) for x in rng.choice(src_pool, c.sources, replace=False)]
            pool = [v for v in pool0 if v not in sources]
            rng.shuffle(pool)
            edges, meta, nvict = defaultdict(list), [], 0
            for v in pool:
                if nvict >= c.victims:
                    break
                fresh = [x for x in sources if x * n + v not in seen and x != v]
                if not fresh:
                    continue
                acts = np.array(alive[v])
                acts = acts[acts <= te.T - c.length]
                if len(acts) == 0:
                    continue
                rng.shuffle(fresh)
                got = 0
                for x in fresh[:c.ppv]:
                    t0 = int(rng.choice(acts))
                    for t in range(t0, t0 + c.length):
                        edges[t].append((x, v))
                    meta.append({'src': x, 'dst': int(v), 't0': t0, 'hist_indeg': nv.get(v, 0), 'stratum': name})
                    got += 1
                nvict += 1
            out = {'edges': {t: np.array(e, dtype=np.int64).T for t, e in edges.items()}, 'ew': 0.5,
                   'remove_real': True, 'meta': meta, 'sources': sources, 'stratum': name}
            fn = './Exps/plans/optc_synth_strat_%s_c%d.pt' % (name, sd)
            torch.save(out, fn)
            print(fn, 'victims', nvict, 'pairs', len(meta), 'occ', sum(len(e) for e in edges.values()),
                  'nv median', float(np.median([m['hist_indeg'] for m in meta])) if meta else None)


if __name__ == '__main__':
    main()
