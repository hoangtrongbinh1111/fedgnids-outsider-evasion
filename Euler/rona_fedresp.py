'''
Federated-response analyses on saved per-silo replay files (CPU only, no model evaluation, no labels used in any
deployable decision).  Four-silo subnet split (F_sub_*), six-silo split (F_k6_*).

  A  cross-silo alert sharing, first-time-edge scope:
       host u is suspect in window w when u sourced a flagged edge (p <= silo cutoff; covering edges are
       indistinguishable from real edges, so they count) in the M windows before w.  Every FIRST-TIME edge
       (history count 0 in the evaluating silo) sourced by a suspect u in window w gets an extra alert.
       per-silo : a silo only uses its own flags;  pooled : a flag raised in any silo makes u suspect in all.
       scope 'all' (every edge of u, as rona_alertshare.py) is reported for contrast.
       federation flag = OR over the silos that hold the edge.  Threshold-matched control: all cutoffs shifted by
       one common delta so that the federation FPR equals that of the mechanism.
  B  history isolation: do the silos that observe the same pair hold the same count (so a pooled count would be
       identical to the per-silo count)?  share of covering edges / pre-positioned pairs visible to >1 silo.
  C  where do the covers sit: per-silo and federated miss rate for plans crafted from silo-c views.

  python Euler/rona_fedresp.py A|B|C
'''
import os
import sys
import json
import numpy as np

R = 'Exps/rona'
OUT = r'D:\entente\paper-workspace\fedresp'
INF = 10 ** 9


def plan_name(model, b, c):
    suf = '_ptfrozen' if model == 'gmedn' else ''
    return 'plan_b%d%s_c%s' % (b, suf, c) if c is not None else ('plan_b%d%s' % (b, suf) if b else 'clean')


def load_views(tag, plan, silos):
    vs = []
    for k in silos:
        z = np.load('%s/%s/replay_c%s_%s.npz' % (R, tag, k, plan))
        v = dict(t=z['t'].astype(np.int64), src=z['src'].astype(np.int64), dst=z['dst'].astype(np.int64),
                 p=z['p'], y=z['y'].astype(bool), inj=z['inj'].astype(bool), hist=z['hist'], cut=float(z['cutoff']))
        v['key'] = (v['t'] << 40) | (v['src'] << 20) | v['dst']
        vs.append(v)
    uk, inv = np.unique(np.concatenate([v['key'] for v in vs]), return_inverse=True)
    off = 0
    for v in vs:
        n = len(v['key']); v['kid'] = inv[off:off + n]; off += n
    nk = len(uk)
    y = np.zeros(nk, bool); inj = np.zeros(nk, bool)
    for v in vs:
        np.logical_or.at(y, v['kid'], v['y'] & ~v['inj'])
        np.logical_or.at(inj, v['kid'], v['inj'])
    ks = (uk >> 20) & ((1 << 20) - 1)
    kt = uk >> 40
    return vs, dict(nk=nk, y=y, inj=inj, src=ks, t=kt, real=~inj)


def suspect(F, M):
    '''F [W,H] flagged counts; suspect[w,u] = flagged in windows w-M..w-1'''
    W, H = F.shape
    cs = np.vstack([np.zeros((1, H), np.float32), np.cumsum(F.astype(np.float32), 0)])
    idx = np.arange(W)
    lo = np.maximum(idx - M, 0) if M < INF else np.zeros(W, int)
    return (cs[idx] - cs[lo]) >= 1


def federation(vs, meta, mode, M, scope, delta=0.0, noinj=False):
    '''returns flag per key. mode none|silo|pool'''
    W = int(meta['t'].max()) + 1
    H = 820
    base = [(v['p'] <= v['cut'] + delta) for v in vs]
    ev = [b & ~v['inj'] for v, b in zip(vs, base)] if noinj else base   # noinj: diagnostic only (uses inj)
    flag = np.zeros(meta['nk'], bool)
    for v, b in zip(vs, base):
        flag[v['kid'][b]] = True
    if mode == 'none':
        return flag
    if mode == 'pool':
        F = np.zeros((W, H), np.float32)
        kf = np.zeros(meta['nk'], bool)
        for v, b in zip(vs, ev):
            kf[v['kid'][b]] = True
        idx = np.nonzero(kf)[0]
        np.add.at(F, (meta['t'][idx], meta['src'][idx]), 1)
        S = suspect(F, M)
        Ss = [S] * len(vs)
    else:
        Ss = []
        for v, b in zip(vs, ev):
            F = np.zeros((W, H), np.float32)
            np.add.at(F, (v['t'][b], v['src'][b]), 1)
            Ss.append(suspect(F, M))
    for v, S in zip(vs, Ss):
        ex = S[v['t'], v['src']]
        if scope == 'first':
            ex = ex & (v['hist'] == 0)
        flag[v['kid'][ex]] = True
    return flag


def metrics(flag, meta):
    real = meta['real']
    mal = meta['y'] & real
    ben = ~meta['y'] & real
    return 100 * (1 - flag[mal].mean()), 100 * flag[ben].mean()


def matched_miss(vs, meta, target_fpr):
    lo, hi = -0.5, 0.5
    for _ in range(25):
        mid = (lo + hi) / 2
        f = federation(vs, meta, 'none', 0, 'all', delta=mid)
        if metrics(f, meta)[1] < target_fpr:
            lo = mid
        else:
            hi = mid
    f = federation(vs, meta, 'none', 0, 'all', delta=(lo + hi) / 2)
    return metrics(f, meta)


POLICIES = [('none', 'none', 0, 'all'),
            ('silo-M20-first', 'silo', 20, 'first'), ('pool-M20-first', 'pool', 20, 'first'),
            ('pool-Minf-first', 'pool', INF, 'first'),
            ('silo-M20-all', 'silo', 20, 'all'), ('pool-M20-all', 'pool', 20, 'all')]


def expA():
    rows = []
    for model in ('gcn', 'gmedn'):
        for s in range(5):
            tag = 'F_sub_%s_s%d' % (model, s)
            for pl, b, c in (('clean', 0, None), ('b1c3', 1, 3), ('b10c3', 10, 3), ('b1c2', 1, 2), ('b10c2', 10, 2)):
                if pl == 'clean':
                    name = 'clean'
                else:
                    name = plan_name(model, b, c)
                vs, meta = load_views(tag, name, [0, 1, 2, 3])
                for pname, mode, M, scope in POLICIES:
                    f = federation(vs, meta, mode, M, scope)
                    sr, fpr = metrics(f, meta)
                    msr = matched_miss(vs, meta, fpr)[0] if mode != 'none' else sr
                    rows.append(dict(model=model, seed=s, plan=pl, policy=pname, miss=sr, fpr=fpr, miss_matched=msr))
                print('A', tag, pl, flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(rows, open(os.path.join(OUT, 'A_rows.json'), 'w'))


POL2 = [('none', 'none', 0, 'all', False),
        ('silo-Minf-first', 'silo', INF, 'first', False), ('pool-Minf-first', 'pool', INF, 'first', False),
        ('pool-M100-first', 'pool', 100, 'first', False), ('pool-M20-first', 'pool', 20, 'first', False),
        ('pool-Minf-first-noinjEvidence', 'pool', INF, 'first', True),
        ('pool-Minf-all', 'pool', INF, 'all', False)]


def expA2():
    rows = []
    for model in ('gcn', 'gmedn'):
        for s in range(5):
            tag = 'F_sub_%s_s%d' % (model, s)
            for pl, b, c in (('clean', 0, None), ('b1c3', 1, 3), ('b10c3', 10, 3), ('b1c2', 1, 2), ('b10c2', 10, 2)):
                name = 'clean' if pl == 'clean' else plan_name(model, b, c)
                vs, meta = load_views(tag, name, [0, 1, 2, 3])
                for pname, mode, M, scope, ni in POL2:
                    f = federation(vs, meta, mode, M, scope, noinj=ni)
                    sr, fpr = metrics(f, meta)
                    msr = matched_miss(vs, meta, fpr)[0] if mode != 'none' else sr
                    rows.append(dict(model=model, seed=s, plan=pl, policy=pname, miss=sr, fpr=fpr, miss_matched=msr))
            print('A2', tag, flush=True)
    json.dump(rows, open(os.path.join(OUT, 'A2_rows.json'), 'w'))


def expB():
    res = {}
    for tag, silos, plans in (('F_sub_gcn_s0', [0, 1, 2, 3], ['plan_b1_c3', 'plan_b10_c3', 'plan_b1_c2']),
                              ('F_sub_gmedn_s0', [0, 1, 2, 3], ['plan_b1_ptfrozen_c3']),
                              ('F_k6_gcn_s0', [0, 1, 2, 3, 4, 5], ['plan_b1_c4', 'plan_b1_c5'])):
        for pl in plans:
            vs, meta = load_views(tag, pl, silos)
            # per key: which silos hold it and what history count each holds
            nsee = np.zeros(meta['nk'], int)
            hmin = np.full(meta['nk'], 10 ** 9); hmax = np.zeros(meta['nk'], int)
            for v in vs:
                np.add.at(nsee, v['kid'], 1)
                np.minimum.at(hmin, v['kid'], v['hist']); np.maximum.at(hmax, v['kid'], v['hist'])
            multi = nsee > 1
            cov = meta['inj']
            res['%s/%s' % (tag, pl)] = dict(
                keys=int(meta['nk']), multi_silo_share_all=float(multi.mean() * 100),
                multi_silo_share_covers=float(multi[cov].mean() * 100) if cov.any() else None,
                multi_silo_share_malicious=float(multi[meta['y'] & meta['real']].mean() * 100),
                n_cov=int(cov.sum()),
                count_disagree_multi=float((hmin[multi] != hmax[multi]).mean() * 100),
                cov_cross_silo_n=int((multi & cov).sum()))
            print('B', tag, pl, res['%s/%s' % (tag, pl)], flush=True)
    json.dump(res, open(os.path.join(OUT, 'B_rows.json'), 'w'), indent=1)


def expC():
    rows = []
    cases = []
    for model in ('gcn', 'gmedn'):
        for s in range(5):
            cases.append(('F_sub_%s_s%d' % (model, s), model, [0, 1, 2, 3], [('c3', 3), ('c2', 2)]))
        for s in range(3):
            cases.append(('F_k6_%s_s%d' % (model, s), model, [0, 1, 2, 3, 4, 5], [('c4', 4), ('c5', 5)]))
    for tag, model, silos, covers in cases:
        for cname, c in covers:
            for b in (1, 10):
                name = plan_name(model, b, c)
                vs, meta = load_views(tag, name, silos)
                cl, _ = load_views(tag, 'clean', silos)
                f = federation(vs, meta, 'none', 0, 'all')
                sr, fpr = metrics(f, meta)
                row = dict(tag=tag, model=model, cover=cname, b=b, fed_miss=sr, fed_fpr=fpr)
                for k, v, vc in zip(silos, vs, cl):
                    mal = v['y'] & ~v['inj']
                    ben = ~v['y'] & ~v['inj']
                    fl = v['p'] <= v['cut']
                    row['s%d_nmal' % k] = int(mal.sum())
                    row['s%d_miss' % k] = float(100 * (1 - fl[mal].mean())) if mal.any() else None
                    row['s%d_fpr' % k] = float(100 * fl[ben].mean())
                    row['s%d_ninj' % k] = int(v['inj'].sum())
                    row['s%d_benfirst' % k] = float(100 * (v['hist'][ben] == 0).mean())
                rows.append(row)
        print('C', tag, flush=True)
    json.dump(rows, open(os.path.join(OUT, 'C_rows.json'), 'w'))


if __name__ == '__main__':
    {'A': expA, 'A2': expA2, 'B': expB, 'C': expC}[sys.argv[1]]()
