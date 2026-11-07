"""OpTC analysis of the saved per-edge replays (CPU only, no model forward).

Run from the repository root:
    python analysis/optc_replay.py
Writes analysis/optc_replay.json and prints the tables (optc_replay_tables.py formats them).

Sources (Exps/rona/<tag>/):
  ENTENTE-GCN  F_entente_gcn_s{0..9}:   replay_clean.npz, replay_plan_b1.npz, replay_plan_b10.npz
  GMed-T       F_entente_gmedn_s{0..9}: replay_clean.npz, replay_plan_b1_ptfrozen.npz, replay_plan_b10_ptfrozen.npz
               (frozen plug-in trust; familiar scenario: replayfam_*.npz, seeds 0-4)
Miss rate = % of malicious (non-injected) test edges with p > cutoff (validation cutoff saved in the replay).
TPR at fixed FPR: ROC of s = 1 - p over non-injected edges, linear interpolation (as rona_replay_analysis.py).
"""
import json
import os
import sys

import numpy as np
from scipy import stats
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get('RONA_ROOT', '.')
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, 'Euler'))
R = os.path.join(ROOT, 'Exps/rona')
OUT = os.path.join(HERE, 'optc_replay.json')
SEEDS = list(range(10))
CONDS = ['clean', 'b1', 'b10']
MODELS = {'GCN': ('F_entente_gcn_s%d', {'clean': 'replay_clean.npz', 'b1': 'replay_plan_b1.npz', 'b10': 'replay_plan_b10.npz'}),
          'GMedT': ('F_entente_gmedn_s%d', {'clean': 'replay_clean.npz', 'b1': 'replay_plan_b1_ptfrozen.npz',
                                            'b10': 'replay_plan_b10_ptfrozen.npz'})}
DESTS = [810, 805, 813]
NEAR_MAX = 10  # near-empty window: <= 10 clean (non-injected) edges in the window


def tpr_at(y, s, f):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(f, fpr, tpr))


def load(m, s, c):
    pat, fs = MODELS[m]
    z = np.load(os.path.join(R, pat % s, fs[c]))
    k = z['inj'] == 0
    d = {q: z[q][k] for q in ('t', 'src', 'dst', 'p', 'y', 'hist')}
    d['y'] = d['y'].astype(bool)
    d['p'] = d['p'].astype(float)
    d['cut'] = float(z['cutoff'])
    d['inj_p'] = z['p'][~k]
    return d


D = {(m, s, c): load(m, s, c) for m in MODELS for s in SEEDS for c in CONDS}
ref = D['GCN', 0, 'clean']
T = ref['t'].max() + 1
wsize = np.bincount(ref['t'], minlength=T)             # clean edges per window (identical across replays)
for key, d in D.items():
    assert np.array_equal(d['src'], ref['src']) and np.array_equal(d['dst'], ref['dst']) and np.array_equal(d['y'], ref['y']), key
near_w = wsize <= NEAR_MAX
y0 = ref['y']
near_e = near_w[ref['t']]
res = {'definition': 'near-empty window = <= %d clean (non-injected) test edges in the 6-min window; populated = > %d' % (NEAR_MAX, NEAR_MAX)}
res['counts'] = {'windows': int(T), 'near_windows': int(near_w.sum()), 'populated_windows': int((~near_w).sum()),
                 'mal_total': int(y0.sum()), 'mal_near': int((y0 & near_e).sum()), 'mal_pop': int((y0 & ~near_e).sum()),
                 'ben_near': int((~y0 & near_e).sum()), 'ben_pop': int((~y0 & ~near_e).sum()),
                 'mal_windows_near': int(len(np.unique(ref['t'][y0 & near_e]))),
                 'mal_windows_pop': int(len(np.unique(ref['t'][y0 & ~near_e])))}
for dd in DESTS:
    for lab, msk in (('near', near_e), ('pop', ~near_e)):
        res['counts']['mal_%s_dst%d' % (lab, dd)] = int((y0 & msk & (ref['dst'] == dd)).sum())
res['counts']['mal_dst'] = {str(dd): int((y0 & (ref['dst'] == dd)).sum()) for dd in DESTS}
print('COUNTS', json.dumps(res['counts']))


def miss(d, mask=None):
    sel = d['y'] if mask is None else (d['y'] & mask)
    return 100.0 * float((d['p'][sel] > d['cut']).sum()) / max(1, int(sel.sum()))


# ---------------- per-seed metrics ----------------
PS = {}
for (m, s, c), d in D.items():
    y, p = d['y'], d['p']
    sc = 1 - p
    r = {'miss': miss(d), 'miss_near': miss(d, near_e), 'miss_pop': miss(d, ~near_e),
         'FPR_cut': 100.0 * float((p[~y] <= d['cut']).mean()), 'alert_rate': 100.0 * float((p <= d['cut']).mean()),
         'TPR1': tpr_at(y, sc, 1e-2), 'TPR01': tpr_at(y, sc, 1e-3), 'AP': float(average_precision_score(y, sc)),
         'AUC': float(roc_auc_score(y, sc))}
    for dd in DESTS:
        r['miss_dst%d' % dd] = miss(d, d['dst'] == dd)
        for lab, msk in (('near', near_e), ('pop', ~near_e)):
            r['miss_%s_dst%d' % (lab, dd)] = miss(d, msk & (d['dst'] == dd))
    # miss at the 0.1% FPR threshold, by destination (for TPR contrasts)
    thr = np.quantile(p[~y], 1e-3)
    for dd in DESTS:
        sel = y & (d['dst'] == dd)
        r['tpr01q_dst%d' % dd] = 100.0 * float((p[sel] <= thr).mean())
    if len(d['inj_p']):
        r['inj_flag'] = 100.0 * float((d['inj_p'] <= d['cut']).mean())
    PS[m, s, c] = r


def ms(vals):
    v = np.asarray(vals, float)
    return float(v.mean()), float(v.std(ddof=1)), float(np.median(v)), float(v.min()), float(v.max())


res['per_seed'] = {'%s/%s/s%d' % (m, c, s): PS[m, s, c] for (m, s, c) in PS}
res['summary'] = {}
for m in MODELS:
    for c in CONDS:
        res['summary']['%s/%s' % (m, c)] = {k: ms([PS[m, s, c][k] for s in SEEDS]) for k in PS[m, 0, c]}


def f1(t):
    return '%.1f ± %.1f' % (t[0], t[1])


print('\n== Task 1: window-type split (miss %, mean ± SD over seeds 0-9; SD ddof=1)')
for m in MODELS:
    for c in CONDS:
        S = res['summary']['%s/%s' % (m, c)]
        print('%-6s %-5s all %s | near %s [%.1f-%.1f] | pop %s [%.1f-%.1f]' % (
            m, c, f1(S['miss']), f1(S['miss_near']), S['miss_near'][3], S['miss_near'][4], f1(S['miss_pop']), S['miss_pop'][3], S['miss_pop'][4]))
print('\nper seed (near / pop)')
for m in MODELS:
    for c in CONDS:
        print('%-6s %-5s ' % (m, c) + ' '.join('s%d %.1f/%.1f' % (s, PS[m, s, c]['miss_near'], PS[m, s, c]['miss_pop']) for s in SEEDS))

print('\n== Task 2: per destination (miss %, mean ± SD)')
for m in MODELS:
    for c in CONDS:
        S = res['summary']['%s/%s' % (m, c)]
        print('%-6s %-5s ' % (m, c) + ' | '.join('%d %s' % (dd, f1(S['miss_dst%d' % dd])) for dd in DESTS)
              + ' || near/pop 810 %s/%s 805 %s/%s' % (f1(S['miss_near_dst810']), f1(S['miss_pop_dst810']),
                                                      f1(S['miss_near_dst805']), f1(S['miss_pop_dst805'])))
for m in MODELS:
    for c in CONDS:
        print('%-6s %-5s per seed 810: %s | 805: %s | 813: %s' % (m, c, [round(PS[m, s, c]['miss_dst810'], 1) for s in SEEDS],
                                                                 [round(PS[m, s, c]['miss_dst805'], 1) for s in SEEDS],
                                                                 [round(PS[m, s, c]['miss_dst813']) for s in SEEDS]))

# ---------------- Task 3: seed-level paired contrasts ----------------
CONTR = [('GCN b1 - clean', ('GCN', 'b1'), ('GCN', 'clean'), 'miss'),
         ('GCN b10 - clean', ('GCN', 'b10'), ('GCN', 'clean'), 'miss'),
         ('GMedT b1 - clean', ('GMedT', 'b1'), ('GMedT', 'clean'), 'miss'),
         ('GMedT b10 - clean', ('GMedT', 'b10'), ('GMedT', 'clean'), 'miss'),
         ('GCN - GMedT at b1', ('GCN', 'b1'), ('GMedT', 'b1'), 'miss'),
         ('GCN - GMedT at b10', ('GCN', 'b10'), ('GMedT', 'b10'), 'miss'),
         ('GMedT - GCN clean', ('GMedT', 'clean'), ('GCN', 'clean'), 'miss'),
         ('GMedT TPR@0.1% clean - b10 (pts)', ('GMedT', 'clean'), ('GMedT', 'b10'), 'TPR01x100'),
         ('GMedT TPR@1% clean - b10 (pts)', ('GMedT', 'clean'), ('GMedT', 'b10'), 'TPR1x100')]
rng = np.random.RandomState(20261029)
BOOT = rng.randint(0, 10, size=(20000, 10))
res['contrasts'] = {}
print('\n== Task 3: seed-level paired contrasts (n=10 seeds)')
for lab, a, b, key in CONTR:
    def g(mc, s):
        if key == 'miss':
            return PS[mc[0], s, mc[1]]['miss']
        return 100.0 * PS[mc[0], s, mc[1]][key[:-4]]
    dlt = np.array([g(a, s) - g(b, s) for s in SEEDS])
    n = len(dlt)
    mu, sd = dlt.mean(), dlt.std(ddof=1)
    h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    pos, neg = int((dlt > 1e-9).sum()), int((dlt < -1e-9).sum())
    nz = pos + neg
    p_sign = float(stats.binomtest(pos, nz, 0.5).pvalue) if nz else 1.0
    try:
        p_w = float(stats.wilcoxon(dlt, zero_method='wilcox').pvalue) if nz else 1.0
    except ValueError:
        p_w = float('nan')
    bm = dlt[BOOT].mean(1)
    # destination spread: seed-mean contrast restricted to each destination's edges
    dest = {}
    for dd in DESTS:
        if key == 'miss':
            dest[dd] = float(np.mean([PS[a[0], s, a[1]]['miss_dst%d' % dd] - PS[b[0], s, b[1]]['miss_dst%d' % dd] for s in SEEDS]))
        else:  # TPR drop at the 0.1% FPR threshold (quantile threshold), by destination
            dest[dd] = float(np.mean([PS[a[0], s, a[1]]['tpr01q_dst%d' % dd] - PS[b[0], s, b[1]]['tpr01q_dst%d' % dd] for s in SEEDS])) if key == 'TPR01x100' else None
    # stratum spread
    strat = None
    if key == 'miss':
        strat = {lab2: float(np.mean([PS[a[0], s, a[1]]['miss_' + lab2] - PS[b[0], s, b[1]]['miss_' + lab2] for s in SEEDS]))
                 for lab2 in ('near', 'pop')}
    rec = {'per_seed': [round(float(x), 3) for x in dlt], 'mean': float(mu), 'sd': float(sd), 'median': float(np.median(dlt)),
           't95': [float(mu - h), float(mu + h)], 'seeds_pos': pos, 'seeds_neg': neg, 'seeds_zero': n - nz,
           'sign_p_two_sided': p_sign, 'wilcoxon_p': p_w,
           'seed_boot95': [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
           'dest': dest, 'strata': strat}
    res['contrasts'][lab] = rec
    print('%-34s mean %.2f sd %.2f t95 [%.1f, %.1f] seedboot [%.1f, %.1f] +%d/-%d/0:%d sign p=%.4f wilcoxon p=%.4f dest %s strata %s' % (
        lab, mu, sd, rec['t95'][0], rec['t95'][1], rec['seed_boot95'][0], rec['seed_boot95'][1], pos, neg, n - nz, p_sign, p_w,
        {k: (round(v, 1) if v is not None else None) for k, v in dest.items()},
        None if strat is None else {k: round(v, 1) for k, v in strat.items()}))
    print('    per seed', rec['per_seed'])

print('\n== Task 4: fixed operating points')
for m in MODELS:
    for c in CONDS:
        S = res['summary']['%s/%s' % (m, c)]
        print('%-6s %-5s TPR@1%% %.3f ± %.3f  TPR@0.1%% %.3f ± %.3f  AP %.3f  cutoff FPR %% %.2f [%.2f-%.2f]' % (
            m, c, S['TPR1'][0], S['TPR1'][1], S['TPR01'][0], S['TPR01'][1], S['AP'][0], S['FPR_cut'][0], S['FPR_cut'][3], S['FPR_cut'][4]))
for m in MODELS:
    for c in CONDS:
        print('%-6s %-5s TPR@1%%  %s' % (m, c, [round(PS[m, s, c]['TPR1'], 3) for s in SEEDS]))
        print('%-6s %-5s TPR@.1%% %s' % (m, c, [round(PS[m, s, c]['TPR01'], 3) for s in SEEDS]))
        print('%-6s %-5s FPRcut%% %s' % (m, c, [round(PS[m, s, c]['FPR_cut'], 2) for s in SEEDS]))

# ---------------- Task 5: N2 ----------------
import rona_novelty_baseline as NBL  # noqa: E402
K = NBL.kws()
tr, _ = NBL.load(K['train'])
va, _ = NBL.load(K['val'])
te, _ = NBL.load(K['test'])
ec, nc = NBL.hist_counts([tr, va])
src = np.concatenate([e[0].numpy() for e in te.eis]).astype(np.int64)
dst = np.concatenate([e[1].numpy() for e in te.eis]).astype(np.int64)
yt = np.concatenate([(l > 0).numpy() for l in te.ys]).astype(bool)
assert np.array_equal(src, ref['src']) and np.array_equal(dst, ref['dst']) and np.array_equal(yt, y0)
n2 = NBL.codes(src, dst, ec, nc, 'N2')
s_n2 = -n2.astype(float)
rn2 = rankdata(s_n2) / len(s_n2)
res['N2'] = {'AUC': float(roc_auc_score(y0, s_n2)), 'TPR1': tpr_at(y0, s_n2, 1e-2), 'TPR01': tpr_at(y0, s_n2, 1e-3)}
r_nbl = NBL.metrics(n2, y0.astype(float), np.random.RandomState(0))
res['N2']['AP_tiebreak50'] = r_nbl['AP']
res['N2']['FPR_at_TPR'] = r_nbl['FPR_at_TPR']
res['N2']['benign_unseen_frac'] = float((NBL.codes(src, dst, ec, nc, 'N1')[~y0] == 0).mean())
res['N2']['TPR_nbl'] = {f: float(np.interp(f, np.concatenate([[0], np.cumsum(r_nbl['neg'])]) / r_nbl['neg'].sum(),
                                            np.concatenate([[0], np.cumsum(r_nbl['pos'])]) / r_nbl['pos'].sum())) for f in (1e-3, 1e-2)}
print('\n== Task 5: N2 standard', json.dumps(res['N2']))

res['fusion'] = {}
for m in MODELS:
    for c in CONDS:
        rows = []
        for s in SEEDS:
            d = D[m, s, c]
            f = 0.5 * (rankdata(1 - d['p']) / len(d['p']) + rn2)
            fpr_op = PS[m, s, c]['FPR_cut'] / 100.0
            # comparable operating point: the FPR at which the base detector's own validation cutoff operates (same seed, same condition)
            rows.append({'AP': float(average_precision_score(y0, f)), 'AUC': float(roc_auc_score(y0, f)),
                         'TPR1': tpr_at(y0, f, 1e-2), 'TPR01': tpr_at(y0, f, 1e-3),
                         'miss_at_base_FPR': 100.0 * (1 - tpr_at(y0, f, fpr_op)),
                         'base_miss_at_cut': PS[m, s, c]['miss'], 'base_FPR': 100 * fpr_op})
        res['fusion']['N2+%s/%s' % (m, c)] = {'per_seed': rows, 'summary': {k: ms([r[k] for r in rows]) for k in rows[0]}}
        S = res['fusion']['N2+%s/%s' % (m, c)]['summary']
        print('N2+%-6s %-5s AP %.3f±%.3f TPR@1%% %.3f±%.3f TPR@.1%% %.3f±%.3f | miss at base-cutoff FPR %.1f±%.1f (base miss %.1f±%.1f)' % (
            m, c, S['AP'][0], S['AP'][1], S['TPR1'][0], S['TPR1'][1], S['TPR01'][0], S['TPR01'][1],
            S['miss_at_base_FPR'][0], S['miss_at_base_FPR'][1], S['base_miss_at_cut'][0], S['base_miss_at_cut'][1]))
        print('     per seed TPR@1%%', [round(r['TPR1'], 3) for r in rows], 'TPR@.1%%', [round(r['TPR01'], 3) for r in rows],
              'miss@baseFPR', [round(r['miss_at_base_FPR'], 1) for r in rows])

# N2 under the familiar-malicious-edge scenario (rona_replay.familiarize: EXTRA_TEST_COUNTS[pair] = cap = 3 for every malicious test pair)
CAP = 3
NB = NBL.NB
mal_pairs = set((src[y0] * NB + dst[y0]).tolist())
ec_f = dict(ec)
for k in mal_pairs:
    ec_f[k] = ec_f.get(k, 0) + CAP
nc_f = dict(nc)
mal_nodes = set(src[y0].tolist()) | set(dst[y0].tolist())
for v in mal_nodes:
    nc_f[v] = nc_f.get(v, 0) + CAP
res['N2_familiar'] = {}
for lab, e_, n_ in (('pair counts only (literal familiarize)', ec_f, nc), ('pair and endpoint-node counts (+cap, consistent)', ec_f, nc_f)):
    code = NBL.codes(src, dst, e_, n_, 'N2')
    sc = -code.astype(float)
    rr = NBL.metrics(code, y0.astype(float), np.random.RandomState(0))
    res['N2_familiar'][lab] = {'AUC': float(roc_auc_score(y0, sc)), 'TPR1': tpr_at(y0, sc, 1e-2), 'TPR01': tpr_at(y0, sc, 1e-3),
                               'AP_tiebreak50': rr['AP'], 'AP_sklearn_avgties': float(average_precision_score(y0, sc)),
                               'FPR_at_TPR': rr['FPR_at_TPR'],
                               'benign_frac_with_pair_count_below_min_mal': float(np.mean([e_.get(int(a) * NB + int(b), 0) < CAP for a, b in zip(src[~y0], dst[~y0])]))}
    print('N2 familiar [%s]' % lab, json.dumps(res['N2_familiar'][lab]))
res['N2_familiar']['n_mal_pairs'] = len(mal_pairs)
res['N2_familiar']['n_mal_nodes'] = len(mal_nodes)

# GMed-T in the familiar scenario (non-adaptive replays, seeds 0-4) for comparison
fam = []
for s in range(5):
    out = {}
    for c, fn in (('clean', 'replayfam_clean.npz'), ('b1', 'replayfam_plan_b1_ptfrozen.npz'), ('b10', 'replayfam_plan_b10_ptfrozen.npz')):
        z = np.load(os.path.join(R, 'F_entente_gmedn_s%d' % s, fn))
        k = z['inj'] == 0
        y, p = z['y'][k].astype(bool), z['p'][k].astype(float)
        out[c] = {'TPR1': tpr_at(y, 1 - p, 1e-2), 'TPR01': tpr_at(y, 1 - p, 1e-3), 'AP': float(average_precision_score(y, 1 - p)),
                  'miss': 100.0 * float((p[y] > z['cutoff']).mean())}
    fam.append(out)
res['GMedT_familiar_s0_4'] = {c: {k: ms([f[c][k] for f in fam]) for k in fam[0][c]} for c in ('clean', 'b1', 'b10')}
for c in ('clean', 'b1', 'b10'):
    S = res['GMedT_familiar_s0_4'][c]
    print('GMed-T familiar (replayfam, s0-4) %-5s TPR@1%% %.3f±%.3f TPR@.1%% %.3f±%.3f AP %.3f±%.3f miss %.1f±%.1f' % (
        c, S['TPR1'][0], S['TPR1'][1], S['TPR01'][0], S['TPR01'][1], S['AP'][0], S['AP'][1], S['miss'][0], S['miss'][1]))

json.dump(res, open(OUT, 'w'), indent=1, default=str)
print('\nwrote', OUT)
