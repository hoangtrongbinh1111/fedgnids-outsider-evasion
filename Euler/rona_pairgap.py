'''
Paired bootstrap of the miss-rate gap ENTENTE-GCN minus GMed-T (ours) on OpTC, ten seeds.
Replay files (replayrf prefix) hold per-edge scores of each model under the adaptive plan.
Resampling units: (i) malicious host pairs (25), (ii) victim destinations (cluster, G of them),
(iii) seeds. Same resample is applied to both models (paired). Seed mean taken inside each resample.
    python Euler/rona_pairgap.py
'''
import itertools, os, numpy as np
root = 'Exps/rona'
SEEDS = range(10)
rng = np.random.default_rng(0)


def load(model, seed, plan):
    z = np.load(os.path.join(root, model % seed, 'replayrf_%s.npz' % plan))
    keep = z['inj'] == 0
    y = z['y'][keep].astype(bool)
    flag = (z['p'][keep] <= z['cutoff'])[y]
    n = int(z['src'].max()) + 1
    src = z['src'][keep][y].astype(np.int64); dst = z['dst'][keep][y].astype(np.int64)
    return flag, src * (n + 1) + dst, dst


def tables(model, plan):
    D = [load(model, s, plan) for s in SEEDS]
    return D


def main():
    out = []
    for b, pg, pm in ((1, 'plan_b1', 'plan_b1_ptfrozen'), (10, 'plan_b10', 'plan_b10_ptfrozen')):
        G = tables('F_entente_gcn_s%d', pg); M = tables('F_entente_gmedn_s%d', pm)
        # check same malicious edge set
        same = all(np.array_equal(np.sort(g[1]), np.sort(m[1])) for g, m in zip(G, M))
        pairs = np.unique(np.concatenate([g[1] for g in G]))
        dsts = np.unique(np.concatenate([g[2] for g in G]))
        pd_ = np.array([np.concatenate([g[2][g[1] == p] for g in G[:1]])[0] if (G[0][1] == p).any() else
                        next(g[2][g[1] == p][0] for g in G if (g[1] == p).any()) for p in pairs])
        def mk(D):
            tot = np.zeros((10, len(pairs))); miss = np.zeros((10, len(pairs)))
            for i, (f, pr, _) in enumerate(D):
                idx = np.searchsorted(pairs, pr)
                np.add.at(tot[i], idx, 1); np.add.at(miss[i], idx, ~f)
            return tot, miss
        tg, mg = mk(G); tm, mm = mk(M)
        def gap(sel_w):  # sel_w: weight per pair (resample multiplicities)
            a = (mg * sel_w).sum(1) / np.maximum((tg * sel_w).sum(1), 1e-9)
            c = (mm * sel_w).sum(1) / np.maximum((tm * sel_w).sum(1), 1e-9)
            return 100 * a.mean(), 100 * c.mean(), 100 * (a - c).mean()
        ones = np.ones(len(pairs))
        pt = gap(ones)
        res = {'b': b, 'same_edges': same, 'n_pairs': len(pairs), 'dsts': dsts.tolist(),
               'pairs_per_dst': [int((pd_ == d).sum()) for d in dsts],
               'edges_per_dst_seed0': [int((G[0][2] == d).sum()) for d in dsts], 'point': pt}
        # pair-level
        bs = []
        for _ in range(4000):
            w = np.bincount(rng.integers(0, len(pairs), len(pairs)), minlength=len(pairs)).astype(float)
            bs.append(gap(w))
        bs = np.array(bs)
        res['pair'] = {k: np.percentile(bs[:, j], [2.5, 97.5]).round(1).tolist() for j, k in enumerate(['gcn', 'gmedT', 'gap'])}
        # destination cluster: exact enumeration of all |D|^|D| resamples
        k = len(dsts); vals = []
        for pick in itertools.product(range(k), repeat=k):
            w = np.zeros(len(pairs))
            for j in pick: w += (pd_ == dsts[j])
            vals.append(gap(w))
        vals = np.array(vals)
        res['dst_exact'] = {kk: [round(float(vals[:, j].min()), 1), round(float(np.percentile(vals[:, j], 2.5)), 1),
                                 round(float(np.percentile(vals[:, j], 97.5)), 1), round(float(vals[:, j].max()), 1)]
                            for j, kk in enumerate(['gcn', 'gmedT', 'gap'])}
        res['dst_exact_note'] = '[min, p2.5, p97.5, max] over the 27 resamples (incl. degenerate single-destination ones)'
        # leave-one-destination-out and per-destination
        res['loo_dst'] = {}
        res['per_dst'] = {}
        for d in dsts:
            res['loo_dst'][int(d)] = [round(x, 1) for x in gap((pd_ != d).astype(float))]
            res['per_dst'][int(d)] = [round(x, 1) for x in gap((pd_ == d).astype(float))]
        # pair-level gap per seed sd, seed-level bootstrap
        a = (mg.sum(1) / tg.sum(1)); c = (mm.sum(1) / tm.sum(1)); dd = 100 * (a - c)
        res['per_seed_gap'] = dd.round(1).tolist()
        sb = [dd[rng.integers(0, 10, 10)].mean() for _ in range(4000)]
        res['seed_boot'] = np.percentile(sb, [2.5, 97.5]).round(1).tolist()
        # two-way: resample pairs and seeds jointly
        tw = []
        for _ in range(4000):
            w = np.bincount(rng.integers(0, len(pairs), len(pairs)), minlength=len(pairs)).astype(float)
            si = rng.integers(0, 10, 10)
            a = (mg[si] * w).sum(1) / np.maximum((tg[si] * w).sum(1), 1e-9)
            c = (mm[si] * w).sum(1) / np.maximum((tm[si] * w).sum(1), 1e-9)
            tw.append(100 * (a - c).mean())
        res['pair_and_seed'] = np.percentile(tw, [2.5, 97.5]).round(1).tolist()
        # sign check: share of pair resamples with gap > 0 and fraction of pairs where gcn miss > gmed miss
        res['frac_boot_gap_gt0'] = float((bs[:, 2] > 0).mean())
        pr_g = mg.sum(0) / tg.sum(0).clip(1); pr_m = mm.sum(0) / tm.sum(0).clip(1)
        res['pairs_gcn_worse'] = int((pr_g > pr_m).sum()); res['pairs_equal'] = int((pr_g == pr_m).sum())
        res['pairs_gmed_worse'] = int((pr_g < pr_m).sum())
        out.append(res)
        print(res)
    import json
    json.dump(out, open('Exps/pairgap.json', 'w'), indent=1, default=str)


main()
