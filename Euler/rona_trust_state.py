'''
Size of the trust state kept at deployment (frozen history = train + val logs), CPU only.
Counters: one per distinct directed (src,dst) pair (familiarity count, capped at kappa_cap), and one per host
(n_v = distinct history in-neighbours, for the destination reliability).  Reports numbers for the whole log
('All') and, with --silos, for every silo's own log.

    python Euler/rona_trust_state.py --dataset optc --tag F_entente_gmedn_s0
    python Euler/rona_trust_state.py --dataset lanl --tag L_entente_gmedn_s0     (ENT_BUCKET=24 for probation counters)
'''
import argparse, json, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument('--dataset', default='optc')
ap.add_argument('--tag', required=True)
ap.add_argument('--silos', type=int, default=1)
c = ap.parse_args()
if c.dataset == 'lanl':
    import rona_lanl
    rona_lanl.patch()
import rona_attack as A
import rona_run as R
from loaders import rona_hooks as RH

a, s, times, loader, model, h0 = A.load_model(c.tag, torch.device('cpu'))


def stats(h, n):
    pairs = Counter_union(h)
    keys = np.fromiter(pairs.keys(), dtype=np.int64, count=len(pairs))
    vals = np.fromiter(pairs.values(), dtype=np.int64, count=len(pairs))
    if len(keys) == 0:
        return {'distinct_directed_pairs': 0}
    src, dst = keys // n, keys % n
    nodes = np.union1d(src, dst)
    ind = np.bincount(dst[src != dst], minlength=n)
    cap = RH.CFG['cap']
    return {'distinct_directed_pairs': int(len(keys)), 'hosts_in_pairs': int(len(nodes)),
            'hosts_with_in_neighbour': int((ind > 0).sum()), 'max_in_neighbours': int(ind.max()),
            'pairs_count_ge_cap%d' % cap: int((vals >= cap).sum()), 'pairs_count_1': int((vals == 1).sum()),
            'median_count': float(np.median(vals)), 'max_count': int(vals.max()),
            'compact_bytes_pair_counter(8B key+1B count)': int(9 * len(keys)),
            'compact_bytes_in_neighbour_counter(2B/host)': int(2 * len(nodes)),
            'compact_total_MB': float((9 * len(keys) + 2 * len(nodes)) / 2**20)}


def Counter_union(h):
    out = {}
    for ph in ('train', 'val'):
        for k, v in h[ph].items():
            out[k] = out.get(k, 0) + v
    return out


# n is the number of nodes of the loaded data; read it from the validation data of the first client
dk = R.data_kwargs(times, 'val', 'All', s.mc)
p = RH._cache_path(dk)
d = torch.load(p, map_location='cpu')
n = d.num_nodes
out = {'dataset': c.dataset, 'tag': c.tag, 'num_nodes': int(n), 'ENT_BUCKET': RH.BUCKET, 'cap': RH.CFG['cap'],
       'train_windows_note': 'counts = windows with the pair' if not RH.BUCKET else 'counts = distinct %d-window buckets' % RH.BUCKET}
out['All'] = stats(RH.HISTORY['All'], n)
if c.silos:
    for k in sorted({str(v) for v in s.mc.values()}):
        for ph in ('train', 'val'):
            loader(**R.data_kwargs(times, ph, k, s.mc))
        out['silo_%s' % k] = stats(RH.HISTORY[k], n)
print(json.dumps(out, indent=1))
json.dump(out, open('Exps/trust_state_%s.json' % c.dataset, 'w'), indent=1)
