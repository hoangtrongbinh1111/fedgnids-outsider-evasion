'''
E3: are honest clients' updates distinguishable when their training graph carries injected edges?

Re-reads the training logs of seed-0 runs that differ only in --train_inject (H3 pre-positioning
plans, Exps/plans/prepos_k{3,30}.pt) and compares, per client and round, the quantities ENTENTE's
server sees: ||delta w|| (norm_velocity, the input of norm bounding, M = 5), mass (sum over
tensors of cos(cosine), the ACS input) and the resulting aggregation weight.

    python -I Euler/rona_e3_update_stats.py            (run from the ENTENTE folder)
Writes Exps/e3_update_stats.json and Exps/e3_update_stats.md.
'''
import json
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import load_machine_clusters

ROOT = './Exps/rona/'
K = 3
M = 5.0
GROUPS = {
    'gcn': ['F_entente_gcn_s0', 'F_prepos3_gcn_s0', 'F_prepos30_gcn_s0'],
    'gmedn+trust cap3': ['F_entente_gmedn_trust_s0', 'F_prepos3_gmedn_trust_s0', 'F_prepos30_gmedn_trust_s0'],
    'gmedn+trust cap30': ['F_cap30_gmedn_trust_s0', 'F_prepos3_cap30_gmedn_trust_s0',
                          'F_prepos30_cap30_gmedn_trust_s0'],
}
RE_MASS = re.compile(r'mass, norm_velocity, velocity:\s+(\S+)\s+(\S+)')
RE_W = re.compile(r'Weights:\s+tensor\(\[([^\]]+)\]\)')


def parse(tag):
    mass, norm, wts = [], [], []
    with open(os.path.join(ROOT, tag, 'log.txt'), errors='ignore') as f:
        for line in f:
            m = RE_MASS.search(line)
            if m:
                mass.append(float(m.group(1)))
                norm.append(float(m.group(2)))
                continue
            m = RE_W.search(line)
            if m:
                wts.append([float(x) for x in m.group(1).split(',')])
    R = min(len(mass) // K, len(wts))
    return (np.array(mass[:R * K]).reshape(R, K), np.array(norm[:R * K]).reshape(R, K),
            np.array(wts[:R]))


def receiving_clients(plan_path, mc):
    '''Number of injected (snapshot, edge) entries each client sees (src or dst owned).'''
    plan = torch.load(plan_path)
    seen = [0] * K
    for edges in plan.values():
        for s, d in zip(np.asarray(edges[0]).tolist(), np.asarray(edges[1]).tolist()):
            for c in {mc.get(s), mc.get(d)}:
                if c is not None and c < K:
                    seen[c] += 1
    return seen


def compare(clean, pois):
    mc_, nc, wc = clean
    mp, np_, wp = pois
    R = min(len(nc), len(np_))
    nc, np_, mc_, mp, wc, wp = nc[:R], np_[:R], mc_[:R], mp[:R], wc[:R], wp[:R]
    # skip round 1: every client moves far from the fresh global init (norm ~3.4 in all runs)
    sl = slice(1, R)
    out = {'rounds': int(R)}
    for k in range(K):
        rel = np.abs(np_[sl, k] - nc[sl, k]) / nc[sl, k]
        # clean range of client k over rounds 2..R; is the poisoned trajectory outside it?
        lo, hi = nc[sl, k].min(), nc[sl, k].max()
        outside = float(np.mean((np_[sl, k] < lo) | (np_[sl, k] > hi)))
        out['client%d' % k] = {
            'norm_clean_mean': float(nc[sl, k].mean()), 'norm_pois_mean': float(np_[sl, k].mean()),
            'norm_rel_diff_median': float(np.median(rel)), 'norm_rel_diff_max': float(rel.max()),
            'frac_rounds_outside_clean_range': outside,
            'clipped_clean': float(np.mean(nc[:, k] > M)), 'clipped_pois': float(np.mean(np_[:, k] > M)),
            'mass_clean_mean': float(mc_[sl, k].mean()), 'mass_pois_mean': float(mp[sl, k].mean()),
            'weight_clean_mean': float(wc[sl, k].mean()), 'weight_pois_mean': float(wp[sl, k].mean()),
        }
    return out


def main():
    mc = load_machine_clusters('./data/fl_lanl/ip_dict.json', './Euler/optc_2_2.json', 'OPTC')
    res = {'receiving_entries': {k: receiving_clients('./Exps/plans/prepos_%s.pt' % k, mc)
                                 for k in ('k3', 'k30')}, 'groups': {}}
    for g, (clean_tag, *pois_tags) in GROUPS.items():
        clean = parse(clean_tag)
        res['groups'][g] = {'clean': clean_tag}
        for t in pois_tags:
            res['groups'][g][t] = compare(clean, parse(t))
    os.makedirs('./Exps', exist_ok=True)
    json.dump(res, open('./Exps/e3_update_stats.json', 'w'), indent=1)

    L = ['# E3: update statistics with vs without injected training edges (seed 0)', '',
         'Injected (snapshot, edge) entries seen per client (src or dst owned): ' +
         ', '.join('%s %s' % kv for kv in res['receiving_entries'].items()), '',
         'Rounds 2..R. rel = |norm_pois - norm_clean| / norm_clean per round. '
         '"outside" = fraction of rounds whose poisoned norm falls outside the clean run\'s range. '
         'Norm bounding clips at M = 5.', '',
         '| model | run | client | norm clean | norm pois | rel med | rel max | outside | clipped c/p | '
         'mass c/p | weight c/p |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for g, d in res['groups'].items():
        for t, r in d.items():
            if t == 'clean':
                continue
            for k in range(K):
                x = r['client%d' % k]
                L.append('| %s | %s | %d | %.3f | %.3f | %.3f | %.3f | %.2f | %.2f/%.2f | %.3f/%.3f | %.3f/%.3f |' % (
                    g, t, k, x['norm_clean_mean'], x['norm_pois_mean'], x['norm_rel_diff_median'],
                    x['norm_rel_diff_max'], x['frac_rounds_outside_clean_range'], x['clipped_clean'],
                    x['clipped_pois'], x['mass_clean_mean'], x['mass_pois_mean'], x['weight_clean_mean'],
                    x['weight_pois_mean']))
    open('./Exps/e3_update_stats.md', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
