'''
Extra rows for Table 1 (OpTC, CPU only): non-learned novelty rules N1 / N2 and a GIDS-Lite-style detector
(pair-history features + gradient-boosted link classifier; after Zhao & Hassan, CCS 2026) evaluated
(i) clean, (ii) on the saved adaptive plans of ENTENTE-GCN (plan_b<b>.pt) and of GMed-T
(plan_b<b>_ptfrozen.pt), seeds 0-9, replayed as inserted edges.  Cutoff rule: the largest cutoff whose false-positive
rate on the validation period is <= 1% (rules; ties are not split) or the 1% quantile of the validation scores
(GIDS-Lite).  History for the rules/features is frozen (train + val logs), as for the frozen trust of GMed-T; the
'causal' variant of N1/N2 counts every edge (inserted ones too) after its window.

    python Euler/rona_novelty_rows.py            ->  Exps/novelty_rows.json
'''
import json
import sys

import numpy as np
import torch

sys.path.insert(0, 'Euler')
import rona_novelty_baseline as nb
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

NB, M = nb.NB, nb.M
K = nb.kws()
tr, _ = nb.load(K['train'])
va, _ = nb.load(K['val'])
te, _ = nb.load(K['test'])
BUD = (1, 10)


def edges_of(d, t):
    e = d.eis[t].numpy().astype(np.int64)
    return e[0], e[1]


def plan_edges(path):
    plan = torch.load(path, map_location='cpu')
    out = {}
    for t, e in plan.items():
        e = np.asarray(e)
        if e.size == 0:
            continue
        have = set((te.eis[t][0].numpy().astype(np.int64) * NB + te.eis[t][1].numpy()).tolist())
        seen, S, D = set(), [], []
        for s, d in zip(e[0].tolist(), e[1].tolist()):
            k = s * NB + d
            if s != d and k not in have and k not in seen:
                seen.add(k)
                S.append(s)
                D.append(d)
        if S:
            out[int(t)] = (np.array(S, np.int64), np.array(D, np.int64))
    return out


class Hist:
    def __init__(self):
        self.pc, self.last, self.nc = {}, {}, {}
        self.nbr, self.outc, self.inc = {}, {}, {}

    def update(self, s, d, t, sets=True):
        # pair count = number of windows containing the directed pair; node count = number of windows in which
        # the node appears as source or destination (definitions of rona_novelty_baseline.hist_counts)
        keys = np.unique(s * NB + d).tolist()
        for k in keys:
            self.pc[k] = self.pc.get(k, 0) + 1
            self.last[k] = t
        for v in np.unique(np.concatenate([s, d])).tolist():
            self.nc[v] = self.nc.get(v, 0) + 1
        for a, b in zip(s.tolist(), d.tolist()):
            self.outc[a] = self.outc.get(a, 0) + 1
            self.inc[b] = self.inc.get(b, 0) + 1
            if sets:
                self.nbr.setdefault(a, set()).add(b)
                self.nbr.setdefault(b, set()).add(a)

    def counts(self, s, d):
        ce = np.array([self.pc.get(a * NB + b, 0) for a, b in zip(s.tolist(), d.tolist())], np.int64)
        cd = np.array([self.nc.get(b, 0) for b in d.tolist()], np.int64)
        cs = np.array([self.nc.get(a, 0) for a in s.tolist()], np.int64)
        return ce, cd, cs

    def io(self, v):
        i, o = self.inc.get(v, 0), self.outc.get(v, 0)
        return (i - o) / (i + o + 1.0)

    def feats(self, s, d, t):
        rows = []
        for a, b in zip(s.tolist(), d.tolist()):
            k = a * NB + b
            gap = (t - self.last[k]) if k in self.last else 100000
            na, nb_ = self.nbr.get(a, set()), self.nbr.get(b, set())
            cn = len(na & nb_) if len(na) < len(nb_) else len(nb_ & na)
            rows.append((np.log1p(self.pc.get(k, 0)), np.log1p(gap), np.log1p(cn), self.io(b), self.io(a),
                         np.log1p(self.nc.get(a, 0)), np.log1p(self.nc.get(b, 0))))
        return np.array(rows, np.float32).reshape(-1, 7)


def rule_code(h, s, d, mode):
    ce, cd, cs = h.counts(s, d)
    return ce if mode == 'N1' else (ce * M + cd) * M + cs


def cutoff_code(codes, fpr=0.01):
    u, c = np.unique(codes, return_counts=True)
    cum = np.cumsum(c) / c.sum()
    ok = np.where(cum <= fpr)[0]
    return u[ok[-1]] if len(ok) else u[0] - 1


def readout(flag, inj_flag, inj_t, y, tt):
    alarmed = set(inj_t[inj_flag].tolist()) if len(inj_t) else set()
    quiet = np.array([t not in alarmed for t in tt[y]], bool)
    return {'SR': float(100 * (~flag[y]).mean()), 'SR_st': float(100 * (~flag[y] & quiet).mean()),
            'FPR': float(100 * flag[~y].mean()), 'Flag': float(100 * inj_flag.mean()) if len(inj_flag) else None}


def inj_arrays(plan):
    S, D, T = [], [], []
    for t, (s, d) in plan.items():
        S.append(s); D.append(d); T.append(np.full(len(s), t))
    if not S:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(S), np.concatenate(D), np.concatenate(T)


# ---- history after train; validation codes use the train history only --------------------------------------
H = Hist()
for t in range(tr.T):
    H.update(*edges_of(tr, t), t)
val_codes = {'N1': [], 'N2': []}
for t in range(va.T):
    s, d = edges_of(va, t)
    for m in val_codes:
        val_codes[m].append(rule_code(H, s, d, m))
val_codes = {m: np.concatenate(v) for m, v in val_codes.items()}
cut = {m: cutoff_code(val_codes[m]) for m in val_codes}
print('val cutoffs', cut, {m: float((val_codes[m] <= cut[m]).mean()) for m in cut}, flush=True)

# ---- GIDS-Lite training: causal features on train windows, positives = real edges, negatives = random endpoints -
rng = np.random.default_rng(0)
Hc = Hist()
X, Yl = [], []
nodes = np.unique(np.concatenate([np.concatenate(edges_of(tr, t)) for t in range(tr.T)]))
PER = 1000
for t in range(tr.T):
    s, d = edges_of(tr, t)
    if t >= 50 and len(s):
        pick = rng.choice(len(s), min(PER, len(s)), replace=False)
        sp, dp = s[pick], d[pick]
        flip = rng.random(len(pick)) < 0.5
        sn = np.where(flip, rng.choice(nodes, len(pick)), sp)
        dn = np.where(flip, dp, rng.choice(nodes, len(pick)))
        X.append(Hc.feats(sp, dp, t)); Yl.append(np.ones(len(pick)))
        X.append(Hc.feats(sn, dn, t)); Yl.append(np.zeros(len(pick)))
    Hc.update(s, d, t)
X, Yl = np.concatenate(X), np.concatenate(Yl)
print('gids-lite train rows', X.shape, flush=True)
Xv = []
for t in range(va.T):
    s, d = edges_of(va, t)
    Xv.append(Hc.feats(s, d, tr.T + t))
    Hc.update(s, d, tr.T + t)
Xv = np.concatenate(Xv)
for t in range(va.T):
    H.update(*edges_of(va, t), tr.T + t)
T0 = tr.T + va.T
src = np.concatenate([edges_of(te, t)[0] for t in range(te.T)])
dst = np.concatenate([edges_of(te, t)[1] for t in range(te.T)])
tt = np.concatenate([np.full(te.eis[t].size(1), t) for t in range(te.T)])
y = np.concatenate([(l > 0).numpy() for l in te.ys]).astype(bool)
Xt = np.concatenate([Hc.feats(*edges_of(te, t), T0 + t) for t in range(te.T)])
print('test edges', len(y), 'malicious', int(y.sum()), flush=True)

plans, inj = {}, {}
for seed in range(10):
    for b in BUD:
        plans[('gcn', b, seed)] = plan_edges('Exps/rona/F_entente_gcn_s%d/plan_b%d.pt' % (seed, b))
        plans[('ours', b, seed)] = plan_edges('Exps/rona/F_entente_gmedn_s%d/plan_b%d_ptfrozen.pt' % (seed, b))
inj = {k: inj_arrays(v) for k, v in plans.items()}
rng2 = np.random.RandomState(0)
OUT = {'n_mal': int(y.sum()), 'n_benign': int((~y).sum())}

# ---- N1 / N2 with frozen history ---------------------------------------------------------------------------------
for m in ('N1', 'N2'):
    code = rule_code(H, src, dst, m)
    flag = code <= cut[m]
    res = nb.metrics(code, y.astype(float), rng2, nshuf=10)
    roc = np.array(res['roc'])
    r = {'cutoff_val': int(cut[m]), 'clean': readout(flag, np.zeros(0, bool), np.zeros(0, int), y, tt)}
    r['clean'].update(AP=res['AP'], AUC=res['AUC'])
    r['TPR@0.1%FPR'] = float(np.interp(1e-3, roc[:, 0], roc[:, 1]))
    r['TPR@1%FPR'] = float(np.interp(1e-2, roc[:, 0], roc[:, 1]))
    for key in inj:
        s_, d_, t_ = inj[key]
        ifl = rule_code(H, s_, d_, m) <= cut[m]
        r.setdefault('attack_%s_b%d' % key[:2], []).append(readout(flag, ifl, t_, y, tt))
    # matched read-out: cutoff at 1% benign test FPR, the tie-group at the boundary is flagged with probability q
    ub, cb = np.unique(code[~y], return_counts=True)
    cumb = np.cumsum(cb) / cb.sum()
    g = int(np.searchsorted(cumb, 0.01, side='left'))
    prev = cumb[g - 1] if g > 0 else 0.0
    cg, q = ub[g], (0.01 - prev) / (cb[g] / cb.sum())
    mr = np.random.RandomState(1)

    def mflag(c):
        return (c < cg) | ((c == cg) & (mr.rand(len(c)) < q))
    rows = []
    for key in inj:
        s_, d_, t_ = inj[key]
        ic = rule_code(H, s_, d_, m)
        acc = [readout(mflag(code), mflag(ic), t_, y, tt) for _ in range(20)]
        rows.append({k: (float(np.mean([a[k] for a in acc])) if acc[0][k] is not None else None) for k in acc[0]})
        r.setdefault('matched_%s_b%d' % key[:2], []).append(rows[-1])
    acc = [readout(mflag(code), np.zeros(0, bool), np.zeros(0, int), y, tt) for _ in range(20)]
    r['matched_clean'] = {k: float(np.mean([a[k] for a in acc])) for k in ('SR', 'SR_st', 'FPR')}
    OUT[m + '_frozen'] = r
    print(m, r['clean'], r['matched_clean'], flush=True)


# ---- causal (online counting) variant: counts include every earlier test edge, inserted ones too -----------------
def causal_run(m, plan):
    Hh = Hist()
    for t in range(tr.T):
        Hh.update(*edges_of(tr, t), t, sets=False)
    for t in range(va.T):
        Hh.update(*edges_of(va, t), tr.T + t, sets=False)
    codes, icodes, it = [], [], []
    for t in range(te.T):
        s, d = edges_of(te, t)
        codes.append(rule_code(Hh, s, d, m))
        if t in plan:
            ps, pd = plan[t]
            icodes.append(rule_code(Hh, ps, pd, m))
            it.append(np.full(len(ps), t))
            Hh.update(ps, pd, T0 + t, sets=False)
        Hh.update(s, d, T0 + t, sets=False)
    return (np.concatenate(codes), np.concatenate(icodes) if icodes else np.zeros(0, np.int64),
            np.concatenate(it) if it else np.zeros(0, int))


for m in ('N1', 'N2'):
    r = {}
    Hh = Hist()
    for t in range(tr.T):
        Hh.update(*edges_of(tr, t), t, sets=False)
    vc = []
    for t in range(va.T):
        s, d = edges_of(va, t)
        vc.append(rule_code(Hh, s, d, m))
        Hh.update(s, d, tr.T + t, sets=False)
    cc = cutoff_code(np.concatenate(vc))
    code, _, _ = causal_run(m, {})
    r['cutoff_val'] = int(cc)
    r['clean'] = readout(code <= cc, np.zeros(0, bool), np.zeros(0, int), y, tt)
    for b in BUD:
        for who in ('gcn', 'ours'):
            rows = []
            for seed in range(10):
                c2, ic, it = causal_run(m, plans[(who, b, seed)])
                rows.append(readout(c2 <= cc, ic <= cc, it, y, tt))
            r['attack_%s_b%d' % (who, b)] = rows
    OUT[m + '_causal'] = r
    print(m, 'causal', r['clean'], flush=True)

# ---- GIDS-Lite-style ------------------------------------------------------------------------------------------------
G = {'clean': [], 'attack': {}}
for seed in range(10):
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed)
    idx = np.random.default_rng(100 + seed).integers(0, len(X), len(X))   # bootstrap of the training rows per seed
    clf.fit(X[idx], Yl[idx])
    cv = np.quantile(clf.predict_proba(Xv)[:, 1], 0.01)
    pt = clf.predict_proba(Xt)[:, 1]
    flag = pt <= cv
    row = readout(flag, np.zeros(0, bool), np.zeros(0, int), y, tt)
    row['AP'] = float(average_precision_score(y, 1 - pt))
    row['AUC'] = float(roc_auc_score(y, 1 - pt))
    row['TPR@0.1%FPR'] = float((pt[y] <= np.quantile(pt[~y], 0.001)).mean())
    row['SR_m'] = float(100 * (1 - (pt[y] <= np.quantile(pt[~y], 0.01)).mean()))
    G['clean'].append(row)
    for key in inj:
        if key[2] != seed:
            continue
        s_, d_, t_ = inj[key]
        if len(t_):
            Fi = np.concatenate([Hc.feats(s_[t_ == t], d_[t_ == t], T0 + t) for t in np.unique(t_)])
            ti = np.concatenate([t_[t_ == t] for t in np.unique(t_)])
            pi = clf.predict_proba(Fi)[:, 1]
        else:
            ti, pi = t_, np.zeros(0)
        G['attack'].setdefault('%s_b%d' % key[:2], []).append(readout(flag, pi <= cv, ti, y, tt))
    print('gids-lite seed', seed, row, flush=True)
OUT['GIDS-Lite'] = G
json.dump(OUT, open('Exps/novelty_rows.json', 'w'), indent=1, default=float)
print('done')
