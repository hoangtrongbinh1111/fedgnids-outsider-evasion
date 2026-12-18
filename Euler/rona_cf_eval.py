'''Offline evaluation of rona_cf.py dumps. usage: python Euler/rona_cf_eval.py <cf_dump.npz> [fpr=0.01]
SR_m = share of malicious edges NOT flagged (benign non-injected edges at FPR `fpr` of the union rule).
mode "matched": thresholds calibrated on the benign non-injected edges of the graph that is evaluated.
mode "valcal" : thresholds calibrated on the benign clean validation edges (transferred to the test graphs).'''
import sys, json, os
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

dump = np.load(sys.argv[1], allow_pickle=True)
FPR = float(sys.argv[2]) if len(sys.argv) > 2 else 0.01
graphs = [k[:-3] for k in dump.files if k.endswith('_p0') and not k.startswith('val_')]
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))


def std_drift(g, kind, stats):
    '''standardise endpoint drifts by degree bucket (mean/std of log1p drift from `stats`), max over endpoints'''
    m, sd = stats
    z = []
    for e in ('src', 'dst'):
        d = np.log1p(g['d%s_%s' % (e, kind)]); b = g['bk_' + e]
        z.append((d - m[b]) / sd[b])
    return np.maximum(z[0], z[1])


def drift_stats(v, kind):
    m = np.zeros(16); sd = np.ones(16)
    ben = ~v['y']
    for b in range(16):
        x = []
        for e in ('src', 'dst'):
            sel = ben & (v['bk_' + e] == b) & (v['d%s_%s' % (e, kind)] > 0)
            x.append(np.log1p(v['d%s_%s' % (e, kind)][sel]))
        x = np.concatenate(x)
        if len(x) > 20:
            m[b], sd[b] = x.mean(), x.std() + 1e-6
        else:
            m[b], sd[b] = 0, 1
    return m, sd


def load(prefix):
    return {k[len(prefix) + 1:]: dump[k] for k in dump.files if k.startswith(prefix + '_')}


def signals(g, stats):
    s = {}
    for v in sorted({k[3:] for k in g if k.startswith('pt_')}):
        d = logit(g['p0']) - logit(g['pt_' + v])
        s['S1a_' + v] = np.abs(d); s['S1s_' + v] = d
    for kind in ('g', 'e'):
        s['S2%s' % kind] = std_drift(g, kind, stats[kind])
    return s


def union_cal(p_b, s_b, alpha, fpr):
    '''p-cutoff at the alpha*fpr quantile of benign p; signal threshold s.t. union FPR on benign = fpr.'''
    cp = np.quantile(p_b, alpha * fpr) if alpha > 0 else -np.inf
    fp = p_b <= cp
    if alpha >= 1:
        return cp, np.inf
    lo, hi = np.quantile(s_b, 0.5), s_b.max() + 1
    for _ in range(60):
        mid = (lo + hi) / 2
        if (fp | (s_b > mid)).mean() > fpr: lo = mid
        else: hi = mid
    return cp, hi


def sr(g, s, cal, alpha):
    ben = (~g['y']) & (~g['inj']); mal = g['y'] & (~g['inj'])
    c = cal
    cb = ben if c is None else None
    if c is None:
        cp, cs = union_cal(g['p0'][ben], s[ben] if s is not None else None, alpha, FPR) if s is not None else (np.quantile(g['p0'][ben], FPR), np.inf)
    else:
        cp, cs = c
    flag = lambda i: (g['p0'][i] <= cp) | ((s[i] > cs) if s is not None else False)
    return 100 * float((~flag(mal)).mean()), 100 * float(flag(ben).mean()), flag, (cp, cs)


v = load('val')
stats = {k: drift_stats(v, k) for k in ('g', 'e')}
clean = load('clean'); sc = signals(clean, stats)
vs = signals({**v}, stats) if False else None
print('graphs', graphs, 'clean E', len(clean['p0']), 'mal', int(clean['y'].sum()), 'val benign', int((~v['y']).sum()))
ref = {}
for gname in graphs:
    if gname == 'clean': continue
    g = load(gname); sg = signals(g, stats)
    mal_c = clean['y'] & ~clean['inj']; mal_a = g['y'] & ~g['inj']
    print('\n==== %s  plan=%s  injected=%d' % (gname, dump['plans'][int(gname[3:])], int(g['inj'].sum())))
    # reference plain score
    pc = sr(clean, None, None, 1.0); pa = sr(g, None, None, 1.0)
    print('plain p: clean SR_m %.1f attacked %.1f' % (pc[0], pa[0]))
    print('%-14s %5s | %-26s | %-26s | %6s | %s' % ('signal', 'alpha', 'matched SR clean/att (FPR)', 'valcal SR clean/att (FPR)', 'AUC', 'inj flagged % (sig-only 0.5%FPR / union)'))
    names = list(sc.keys())
    rows = []
    for nm in names:
        s_c, s_a = sc[nm], signals(g, stats)[nm]
        if len(s_a) != len(s_c) and False: pass
        auc = roc_auc_score(np.r_[np.zeros(mal_c.sum()), np.ones(mal_a.sum())], np.r_[s_c[mal_c], s_a[mal_a]]) if np.isfinite(s_a).all() else float('nan')
        # val calibration signal: recompute val signal (val has no trusted variants -> only S2)
        for alpha in [float(x) for x in os.environ.get('ALPHAS','0,0.5').split(',')]:
            mc = sr(clean, s_c, None, alpha); ma = sr(g, s_a, None, alpha)
            # injected flagged by signal at the benign sig-only 0.5% quantile and union threshold
            inj = g['inj']; ben = (~g['y']) & (~g['inj'])
            thr_half = np.quantile(s_a[ben], 0.995)
            inj_sig = 100 * float((s_a[inj] > thr_half).mean()) if inj.any() else float('nan')
            inj_un = 100 * float(ma[2](inj).mean()) if inj.any() else float('nan')
            vcell = ''
            if nm.startswith('S2'):
                vv = v; sv = signals({**v, 'p0': v['p0']}, stats)[nm] if False else std_drift(v, nm[2], stats[nm[2]])
                cal = union_cal(v['p0'][~v['y']], sv[~v['y']], alpha, FPR)
                vc = sr(clean, s_c, cal, alpha); va = sr(g, s_a, cal, alpha)
                vcell = '%5.1f/%5.1f (%.2f/%.2f)' % (vc[0], va[0], vc[1], va[1])
            print('%-14s %5.2f | %5.1f/%5.1f (%.2f/%.2f)       | %-26s | %6.3f | %5.1f / %5.1f' % (nm, alpha, mc[0], ma[0], mc[1], ma[1], vcell, auc, inj_sig, inj_un))


# ---- S3b: two-stage rule  flag = (p <= cp1) | (p <= cp2 & s > thr)   (cp2 looser; signal confirms the borderline scores)
def and_cal(p_b, s_b, alpha, q2, fpr):
    cp1 = np.quantile(p_b, alpha * fpr); cp2 = np.quantile(p_b, q2)
    fp = p_b <= cp1; lo, hi = s_b.min() - 1, s_b.max() + 1
    for _ in range(60):
        mid = (lo + hi) / 2
        if (fp | ((p_b <= cp2) & (s_b > mid))).mean() > fpr: lo = mid
        else: hi = mid
    return cp1, cp2, hi


print('\n#### two-stage rule (p<=cp1) | (p<=cp2 & s>thr), matched FPR 1%: SR clean/att  [attacked_minus_clean]')
for gname in graphs:
    if gname == 'clean': continue
    g = load(gname); sg = signals(g, stats)
    print('==', gname)
    for nm in ('S1a_chi10', 'S1a_low50', 'S2g'):
        for alpha in (0.5, 0.8, 0.9):
            for q2 in (0.03, 0.1, 0.3):
                res = []
                for gg, ss in ((clean, sc[nm]), (g, sg[nm])):
                    ben = (~gg['y']) & (~gg['inj']); mal = gg['y'] & (~gg['inj'])
                    cp1, cp2, th = and_cal(gg['p0'][ben], ss[ben], alpha, q2, FPR)
                    fl = lambda i: (gg['p0'][i] <= cp1) | ((gg['p0'][i] <= cp2) & (ss[i] > th))
                    res.append((100 * float((~fl(mal)).mean()), 100 * float(fl(ben).mean()),
                                100 * float(fl(gg['inj']).mean()) if gg['inj'].any() else float('nan')))
                print('%-10s a=%.1f q2=%.2f  SR %5.1f / %5.1f  (gain %5.1f)  FPR %.2f/%.2f  injflag %.1f' % (nm, alpha, q2, res[0][0], res[1][0], res[1][0] - res[0][0], res[0][1], res[1][1], res[1][2]))
