'''
Offline test of cross-silo alert sharing on saved replay files (CPU only, no labels used in any decision).

A host (edge source) is suspect in window w when it produced flagged edges (p <= cutoff) in EARLIER windows
(< w only). Suspect hosts get an extra alert on every edge they source in window w. An edge of the federation
is flagged when any silo that holds it flags it (OR rule, as in rona_fed_or.py).
  per-silo memory : silo k uses only the flags raised in silo k
  pooled memory   : the set of flagged source ids (hashed in a real deployment) is shared, so a host flagged
                    in any silo is suspect in every silo
Evidence = every flagged edge (covering edges included, the defender cannot tell them apart). The variant
'noinj' only counts flagged non-injected edges as evidence; it uses the inj column and is NOT deployable, it
is reported only as a diagnostic of how much the covering edges feed the memory.
Metrics on non-injected edges: SR-miss = share of malicious edges not flagged, FPR = share of benign edges flagged.

  python Euler/rona_alertshare.py
'''
import os, sys, csv
import numpy as np

R = 'Exps/rona'
OUT = r'D:\entente\paper-workspace\alertshare'
INF = 10 ** 9


def keyed(views):
    """merge silo views into unique edge keys; returns per-view key index, key y, key inj-free mask"""
    allk = []
    for v in views:
        allk.append(np.stack([v['t'], v['src'], v['dst']], 1))
    cat = np.concatenate(allk)
    uk, inv = np.unique(cat, axis=0, return_inverse=True)
    inv = inv.ravel()
    off = 0
    for v in views:
        n = len(v['t'])
        v['kid'] = inv[off:off + n]
        off += n
    ny = np.zeros(len(uk), bool); ninj = np.zeros(len(uk), bool)
    for v in views:
        ny[v['kid'][~v['inj']]] |= v['y'][~v['inj']]
        ninj[v['kid'][~v['inj']]] = True   # key is a genuine (non-injected) edge in at least one view
    return len(uk), ny, ninj


def load(files):
    vs = []
    for f in files:
        z = np.load(f)
        vs.append(dict(t=z['t'].astype(np.int64), src=z['src'].astype(np.int64), dst=z['dst'].astype(np.int64),
                       p=z['p'], y=z['y'].astype(bool), inj=z['inj'].astype(bool), cut=float(z['cutoff'])))
    return vs


def suspect_matrix(F, M, n, decay):
    """F [W,H] binary flagged-in-window. returns S [W,H] bool using windows < w only"""
    W, H = F.shape
    Fi = F.astype(np.float32)
    if decay < 1.0:
        S = np.zeros((W, H), np.float32); s = np.zeros(H, np.float32)
        for w in range(W):
            S[w] = s
            s = decay * (s + Fi[w])
        return S >= n
    cs = np.vstack([np.zeros((1, H), np.float32), np.cumsum(Fi, 0)])  # cs[w]=sum F[:w]
    idx = np.arange(W)
    lo = np.maximum(idx - M, 0) if M < INF else np.zeros(W, int)
    return (cs[idx] - cs[lo]) >= n


def evaluate(views, nk, ny, ninj, mode, M, n, decay, evid):
    W = max(int(v['t'].max()) for v in views) + 1
    H = max(int(v['src'].max()) for v in views) + 1
    flagk = np.zeros(nk, bool)
    # base flags
    fl = []
    for v in views:
        f = v['p'] <= v['cut']; fl.append(f)
        flagk[v['kid'][f]] = True
    base = flagk.copy()
    if mode != 'none':
        Fs = []
        for v, f in zip(views, fl):
            e = f & ~v['inj'] if evid == 'noinj' else f
            F = np.zeros((W, H), bool); F[v['t'][e], v['src'][e]] = True
            Fs.append(F)
        if mode == 'pooled':
            P = np.logical_or.reduce(Fs); Ss = [suspect_matrix(P, M, n, decay)] * len(views)
        else:
            Ss = [suspect_matrix(F, M, n, decay) for F in Fs]
        for v, S in zip(views, Ss):
            flagk[v['kid'][S[v['t'], v['src']]]] = True
    mal = ny & ninj; ben = ~ny & ninj
    return 100 * (1 - flagk[mal].mean()), 100 * flagk[ben].mean(), int(mal.sum()), int(ben.sum())


POL = [('M1n1', 1, 1, 1.0), ('M5n1', 5, 1, 1.0), ('M5n2', 5, 2, 1.0), ('M20n1', 20, 1, 1.0), ('M20n2', 20, 2, 1.0),
       ('M20n3', 20, 3, 1.0), ('Minfn1', INF, 1, 1.0), ('Minfn3', INF, 3, 1.0), ('dec0.9th1', INF, 1, 0.9),
       ('dec0.9th2', INF, 2, 0.9)]


def cases():
    out = []   # (family, model, seed, plan, files)
    for model in ('gcn', 'gmedn'):
        pt = '_ptfrozen' if model == 'gmedn' else ''
        for s in range(5):
            d = '%s/F_sub_%s_s%d' % (R, model, s)
            for plan, suf in (('clean', ''), ('b1', '_plan_b1' + pt), ('b10', '_plan_b10' + pt),
                              ('b1c3', '_plan_b1%s_c3' % pt), ('b10c3', '_plan_b10%s_c3' % pt)):
                if plan == 'clean':
                    fs = ['%s/replay_c%d_clean.npz' % (d, k) for k in range(4)]
                else:
                    fs = ['%s/replay_c%d%s.npz' % (d, k, suf) for k in range(4)]
                if all(os.path.exists(f) for f in fs):
                    out.append(('sub4', model, s, plan, fs))
        for s in range(10):
            d = '%s/F_entente_%s_s%d' % (R, model, s)
            for plan, suf in (('clean', 'clean'), ('b1', 'plan_b1' + pt), ('b10', 'plan_b10' + pt)):
                f = '%s/replayrf_%s.npz' % (d, suf)
                if os.path.exists(f):
                    out.append(('ent3', model, s, plan, [f]))
    return out


def run_main():
    rows = []
    for fam, model, s, plan, fs in cases():
        views = load(fs)
        nk, ny, ninj = keyed(views)
        sr, fp, nm, nb = evaluate(views, nk, ny, ninj, 'none', 0, 0, 1.0, 'all')
        rows.append([fam, model, s, plan, 'none', 'none', 'all', round(sr, 3), round(fp, 3), nm, nb])
        modes = ['persilo', 'pooled'] if fam == 'sub4' else ['pooled']   # ent3 has one global score file: no silo views
        for mode in modes:
            for evid in ('all', 'noinj'):
                if evid == 'noinj' and plan == 'clean':
                    continue
                for name, M, n, dec in POL:
                    sr, fp, nm, nb = evaluate(views, nk, ny, ninj, mode, M, n, dec, evid)
                    rows.append([fam, model, s, plan, mode, name, evid, round(sr, 3), round(fp, 3), nm, nb])
        print(fam, model, s, plan, 'done', flush=True)
    with open(os.path.join(OUT, 'alertshare.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['family', 'model', 'seed', 'plan', 'mode', 'policy', 'evidence', 'SR_miss_pct', 'FPR_pct', 'n_mal', 'n_ben'])
        w.writerows(rows)


def base_at(views, nk, ny, ninj, delta):
    flagk = np.zeros(nk, bool)
    for v in views:
        flagk[v['kid'][v['p'] <= v['cut'] + delta]] = True
    mal = ny & ninj; ben = ~ny & ninj
    return 100 * (1 - flagk[mal].mean()), 100 * flagk[ben].mean()


def matched_baseline(views, nk, ny, ninj, target_fpr):
    """no-mechanism detector whose cutoffs are all shifted by one common delta until its FPR equals target"""
    lo, hi = -0.5, 0.5
    for _ in range(40):
        mid = (lo + hi) / 2
        if base_at(views, nk, ny, ninj, mid)[1] < target_fpr: lo = mid
        else: hi = mid
    return base_at(views, nk, ny, ninj, hi)


def run_matched():
    rows = []
    sel = [p for p in POL if p[0] in ('M5n2', 'M20n1', 'M20n3', 'Minfn1', 'Minfn3', 'dec0.9th1')]
    for fam, model, s, plan, fs in cases():
        views = load(fs); nk, ny, ninj = keyed(views)
        modes = ['persilo', 'pooled'] if fam == 'sub4' else ['pooled']
        for mode in modes:
            for evid in ('all', 'noinj'):
                if evid == 'noinj' and plan == 'clean': continue
                for name, M, n, dec in sel:
                    sr, fp, _, _ = evaluate(views, nk, ny, ninj, mode, M, n, dec, evid)
                    bsr, bfp = matched_baseline(views, nk, ny, ninj, fp)
                    rows.append([fam, model, s, plan, mode, name, evid, round(sr, 3), round(fp, 3), round(bsr, 3), round(bfp, 3)])
        print('matched', fam, model, s, plan, flush=True)
    with open(os.path.join(OUT, 'alertshare_matched.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['family', 'model', 'seed', 'plan', 'mode', 'policy', 'evidence', 'SR_mech', 'FPR_mech', 'SR_threshold_matched', 'FPR_threshold_matched'])
        w.writerows(rows)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'matched': run_matched()
    else: run_main()
