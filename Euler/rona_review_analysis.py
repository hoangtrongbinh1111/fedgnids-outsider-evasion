'''
Review analyses on the per-edge replays written by rona_replay.py (CPU, no model).

    python Euler/rona_review_analysis.py   ->  Exps/review_analysis.json (+ printed tables)

All rates are computed on the original test edges (injected edges excluded), exactly as in
rona_run.evaluate; injected edges only enter the injected-flag rate.
'''
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

sys.path.insert(0, 'Euler')
import rona_novelty_baseline as NBL  # noqa: E402

D = 'Exps/rona'
SEEDS = [int(x) for x in os.environ.get('RONA_SEEDS', '0,1,2,3,4').split(',')]
BUD = [1, 2, 5, 10]
RNG = np.random.RandomState(0)


def load(tag, name):
    p = os.path.join(D, tag, name)
    return dict(np.load(p)) if os.path.exists(p) else None


def tpr_at(y, s, f):
    '''TPR at FPR f; s = anomaly score (high = anomalous); linear interpolation of the ROC.'''
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(f, fpr, tpr))


def pauc(y, s, f=0.01):
    fpr, tpr, _ = roc_curve(y, s)
    grid = np.linspace(0, f, 201)
    return float(np.trapz(np.interp(grid, fpr, tpr), grid) / f)


def basic(r):
    keep = r['inj'] == 0
    y, p = r['y'][keep].astype(bool), r['p'][keep]
    flag = p <= r['cutoff']
    s = 1 - p
    out = {'AP': float(average_precision_score(y, s)), 'AUC': float(roc_auc_score(y, s)),
           'SR': float(1 - flag[y].mean()), 'FPR_cut': float(flag[~y].mean()),
           'TPR@1e-3': tpr_at(y, s, 1e-3), 'TPR@1e-2': tpr_at(y, s, 1e-2), 'pAUC@1e-2': pauc(y, s)}
    if r['inj'].any():
        out['inj_flag'] = float((r['p'][r['inj'] == 1] <= r['cutoff']).mean())
        out['inj_unseen'] = float((r['hist'][r['inj'] == 1] == 0).mean())
    return out


def pair_table(r):
    '''per malicious host pair: occurrences and misses (at the cutoff)'''
    keep = (r['inj'] == 0) & (r['y'] == 1)
    miss = r['p'][keep] > r['cutoff']
    pairs = r['src'][keep].astype(np.int64) * 100000 + r['dst'][keep]
    tab = defaultdict(lambda: [0, 0])
    for k, m in zip(pairs.tolist(), miss.tolist()):
        tab[k][0] += 1
        tab[k][1] += int(m)
    return tab


def mean_std(xs):
    xs = [x for x in xs if x is not None]
    return (float(np.mean(xs)), float(np.std(xs)), len(xs)) if xs else (None, None, 0)


def agg(rows, keys):
    return {k: mean_std([r[k] for r in rows if r is not None and k in r]) for k in keys}


def fmt(ms, pct=False, d=3):
    m, s, n = ms
    if m is None:
        return '--'
    return ('%.1f±%.1f' % (100 * m, 100 * s)) if pct else ('%.*f±%.*f' % (d, m, d, s))


def novelty_codes():
    K = NBL.kws()
    tr, _ = NBL.load(K['train'])
    va, _ = NBL.load(K['val'])
    te, _ = NBL.load(K['test'])
    ec, nc = NBL.hist_counts([tr, va])
    src = np.concatenate([e[0].numpy() for e in te.eis]).astype(np.int64)
    dst = np.concatenate([e[1].numpy() for e in te.eis]).astype(np.int64)
    ews = np.concatenate([w.numpy() for w in te.ews])
    cnt = np.concatenate([c.numpy() for c in te.cnt]) if te.cnt is not None else None
    return NBL.codes(src, dst, ec, nc, 'N2'), NBL.codes(src, dst, ec, nc, 'N1'), src, dst, ews, cnt


def ranks(x):
    '''average ranks in [0,1] (high = anomalous given x high = anomalous)'''
    from scipy.stats import rankdata
    return rankdata(x) / len(x)


def main():
    OUT = {}
    # ---------------- edge weights (epsilon) ----------------
    n2, n1, src0, dst0, ews, cnt = novelty_codes()
    vals, cts = np.unique(np.round(ews, 4), return_counts=True)
    OUT['edge_weight_values'] = {str(v): int(c) for v, c in zip(vals, cts)}
    if cnt is not None:
        OUT['single_event_weight'] = sorted(set(np.round(ews[cnt == 1], 4).tolist()))
    print('edge weights (test):', OUT['edge_weight_values'], 'count==1 ->', OUT.get('single_event_weight'))

    # ---------------- main models ----------------
    models = {'GCN': ('F_entente_gcn_s%d', 'replay_clean.npz', 'replay_plan_b%d.npz'),
              'GMed-T': ('F_entente_gmedn_s%d', 'replay_clean.npz', 'replay_plan_b%d_ptfrozen.npz'),
              'GMed-T stealthy': ('F_entente_gmedn_s%d', None, 'replay_plan_b%d_ptfrozen_s0.1_m0.npz'),
              'GMed-T <- GCN plans': ('F_entente_gmedn_s%d', None, 'replay_plan_b%d_from_F_entente_gcn_s{s}.npz'),
              'GMed-T <- gmedn plans': ('F_entente_gmedn_s%d', None, 'replay_plan_b%d.npz'),
              'GMed-T familiar (non-adaptive)': ('F_entente_gmedn_s%d', 'replayfam_clean.npz', 'replayfam_plan_b%d_ptfrozen.npz')}
    keys = ['AP', 'AUC', 'SR', 'FPR_cut', 'TPR@1e-3', 'TPR@1e-2', 'pAUC@1e-2', 'inj_flag', 'inj_unseen']
    OUT['main'] = {}
    raw = {}
    for name, (tg, cl, at) in models.items():
        OUT['main'][name] = {}
        for cond in ['clean'] + ['b%d' % b for b in BUD]:
            rows = []
            for s in SEEDS:
                tag = tg % s
                if cond == 'clean':
                    if cl is None:
                        continue
                    r = load(tag, cl)
                else:
                    b = int(cond[1:])
                    fn = at.replace('{s}', str(s)) % b
                    r = load(tag, fn)
                if r is None:
                    continue
                raw[(name, cond, s)] = r
                rows.append(basic(r))
            if rows:
                OUT['main'][name][cond] = agg(rows, keys)
    print('\n== main (mean±std over seeds; rates in %)')
    for name, d in OUT['main'].items():
        for cond, v in d.items():
            print('%-32s %-6s n=%d AP %s AUC %s SR %s FPRcut %s TPR@.1%% %s TPR@1%% %s pAUC %s flag %s unseen %s' % (
                name, cond, v['SR'][2], fmt(v['AP']), fmt(v['AUC']), fmt(v['SR'], 1), fmt(v['FPR_cut'], 1, ),
                fmt(v['TPR@1e-3']), fmt(v['TPR@1e-2']), fmt(v['pAUC@1e-2']), fmt(v['inj_flag'], 1), fmt(v['inj_unseen'], 1)))

    # ---------------- per-pair statistics + pair bootstrap ----------------
    OUT['pairs'] = {}
    for name in ('GCN', 'GMed-T'):
        for cond in ['clean'] + ['b%d' % b for b in BUD]:
            occ, miss = defaultdict(int), defaultdict(float)
            nseed = 0
            for s in SEEDS:
                r = raw.get((name, cond, s))
                if r is None:
                    continue
                nseed += 1
                for k, (o, m) in pair_table(r).items():
                    occ[k] += o
                    miss[k] += m
            if not nseed:
                continue
            ks = sorted(occ)
            o = np.array([occ[k] for k in ks], float)
            m = np.array([miss[k] for k in ks], float)
            micro = m.sum() / o.sum()
            per_pair = m / o
            boots = []
            for _ in range(2000):
                idx = RNG.randint(0, len(ks), len(ks))
                boots.append(m[idx].sum() / o[idx].sum())
            OUT['pairs']['%s/%s' % (name, cond)] = {
                'n_pairs': len(ks), 'micro_SR': float(micro), 'micro_CI95': [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                'macro_SR': float(per_pair.mean()), 'pairs_missed_majority': int((per_pair > 0.5).sum()),
                'pairs_never_detected': int((per_pair >= 1 - 1e-12).sum()),
                'share_top6': float(np.sort(o)[::-1][:6].sum() / o.sum())}
    print('\n== per pair (pooled over seeds)')
    for k, v in OUT['pairs'].items():
        print(k, json.dumps(v))

    # ---------------- seed-level detail of the residual misses ----------------
    OUT['seed_pairs'] = {}
    for s in SEEDS:
        for cond in ('clean', 'b10'):
            r = raw.get(('GMed-T', cond, s))
            if r is None:
                continue
            OUT['seed_pairs']['s%d/%s' % (s, cond)] = {str(k): v for k, v in pair_table(r).items() if v[1] > 0}

    # ---------------- degree strata ----------------
    bins = [(1, 5), (6, 10), (11, 20), (21, 10 ** 9)]
    OUT['degree'] = {}
    for name in ('GCN', 'GMed-T'):
        for cond in ('clean', 'b1', 'b10'):
            rows = defaultdict(list)
            for s in SEEDS:
                r = raw.get((name, cond, s))
                if r is None:
                    continue
                keep = (r['inj'] == 0) & (r['y'] == 1)
                deg = r['indeg'][keep]
                miss = r['p'][keep] > r['cutoff']
                for lo, hi in bins:
                    sel = (deg >= lo) & (deg <= hi)
                    if sel.any():
                        rows['%d-%s' % (lo, hi if hi < 10 ** 9 else 'inf')].append((float(miss[sel].mean()), int(sel.sum())))
            OUT['degree']['%s/%s' % (name, cond)] = {k: [float(np.mean([a for a, _ in v])), v[0][1]] for k, v in rows.items()}
    r = raw[('GCN', 'clean', 0)]
    keep = r['inj'] == 0
    host_deg = {}
    for t, d in zip(r['t'][keep].tolist(), r['dst'][keep].tolist()):
        host_deg[(t, d)] = None
    # in-degree per (window, host) with in-degree >= 1
    hd = defaultdict(set)
    for t, s_, d in zip(r['t'][keep].tolist(), r['src'][keep].tolist(), r['dst'][keep].tolist()):
        hd[(t, d)].add(s_)
    all_deg = np.array([len(v) for v in hd.values()])
    mal = (r['y'] == 1) & keep
    mal_deg = np.array([len(hd[(t, d)]) for t, d in set(zip(r['t'][mal].tolist(), r['dst'][mal].tolist()))])
    OUT['indegree_median'] = {'malicious_dst_window': float(np.median(mal_deg)), 'all_dst_window': float(np.median(all_deg)),
                              'malicious_dst_edge': float(np.median(r['indeg'][mal])), 'all_edge': float(np.median(r['indeg'][keep]))}
    print('\n== degree', json.dumps(OUT['degree']), '\nmedians', OUT['indegree_median'])

    # ---------------- previously seen vs novel malicious edges ----------------
    OUT['seen_vs_novel'] = {}
    for name in ('GCN', 'GMed-T'):
        for cond in ('clean', 'b1', 'b10'):
            v = defaultdict(list)
            for s in SEEDS:
                r = raw.get((name, cond, s))
                if r is None:
                    continue
                keep = (r['inj'] == 0) & (r['y'] == 1)
                miss = r['p'][keep] > r['cutoff']
                seen = r['hist'][keep] > 0
                v['seen'].append(float(miss[seen].mean()))
                v['novel'].append(float(miss[~seen].mean()))
                v['n_seen'] = [int(seen.sum())]
            OUT['seen_vs_novel']['%s/%s' % (name, cond)] = {k: (float(np.mean(x)) if k != 'n_seen' else x[0]) for k, x in v.items()}
    print('\n== seen vs novel', json.dumps(OUT['seen_vs_novel']))

    # ---------------- novelty rules + rank fusion with GCN ----------------
    y0 = raw[('GCN', 'clean', 0)]['y'][raw[('GCN', 'clean', 0)]['inj'] == 0].astype(bool)
    s_n2 = -n2.astype(float)  # ascending code = anomalous
    s_n1 = -n1.astype(float)
    OUT['novelty'] = {}
    for nm, sc in (('N1', s_n1), ('N2', s_n2)):
        OUT['novelty'][nm] = {'AUC': float(roc_auc_score(y0, sc)), 'TPR@1e-3': tpr_at(y0, sc, 1e-3),
                              'TPR@1e-2': tpr_at(y0, sc, 1e-2), 'pAUC@1e-2': pauc(y0, sc)}
    OUT['fusion'] = {}
    rn2 = ranks(s_n2)
    for cond in ['clean'] + ['b%d' % b for b in BUD]:
        rows = []
        for s in SEEDS:
            r = raw.get(('GCN', cond, s))
            if r is None:
                continue
            keep = r['inj'] == 0
            y = r['y'][keep].astype(bool)
            sg = ranks(1 - r['p'][keep])
            f = 0.5 * (sg + rn2)
            rows.append({'AP': float(average_precision_score(y, f)), 'AUC': float(roc_auc_score(y, f)),
                         'TPR@1e-3': tpr_at(y, f, 1e-3), 'TPR@1e-2': tpr_at(y, f, 1e-2), 'pAUC@1e-2': pauc(y, f)})
        OUT['fusion'][cond] = agg(rows, ['AP', 'AUC', 'TPR@1e-3', 'TPR@1e-2', 'pAUC@1e-2'])
    print('\n== novelty', json.dumps(OUT['novelty']))
    for cond, v in OUT['fusion'].items():
        print('fusion N2+GCN %-6s AP %s AUC %s TPR@.1%% %s TPR@1%% %s pAUC %s' % (cond, fmt(v['AP']), fmt(v['AUC']), fmt(v['TPR@1e-3']), fmt(v['TPR@1e-2']), fmt(v['pAUC@1e-2'])))

    # ---------------- trust sensitivity (clean) ----------------
    OUT['sweep'] = {}
    for f in sorted(glob.glob(os.path.join(D, 'F_entente_gmedn_s0', 'sweep_*_clean.npz'))) + [None]:
        pre = 'replay' if f is None else os.path.basename(f)[:-len('_clean.npz')]
        name = 't0.1_c3' if f is None else pre[len('sweep_'):]
        rows = [basic(r) for r in (load('F_entente_gmedn_s%d' % s, '%s_clean.npz' % pre) for s in SEEDS) if r is not None]
        OUT['sweep'][name] = agg(rows, ['AP', 'AUC', 'SR', 'FPR_cut', 'TPR@1e-3', 'TPR@1e-2'])
    print('\n== trust sweep (GMed-T clean)')
    for k, v in OUT['sweep'].items():
        print('%-10s n=%d AP %s AUC %s SR %s FPRcut %s TPR@.1%% %s TPR@1%% %s' % (
            k, v['AP'][2], fmt(v['AP']), fmt(v['AUC']), fmt(v['SR'], 1), fmt(v['FPR_cut'], 1), fmt(v['TPR@1e-3']), fmt(v['TPR@1e-2'])))

    json.dump(OUT, open('Exps/review_analysis%s.json' % os.environ.get('RONA_SUFFIX', ''), 'w'), indent=1)


if __name__ == '__main__':
    main()
