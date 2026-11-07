"""LaTeX rows and summary statistics for the ten-seed LANL table (Table 4 of the main text)."""
import json
import os

import numpy as np
from scipy import stats

R = os.environ.get('RONA_EXPS', 'Exps/rona') + '/'
RULE = 0.05  # clean alert rate at the validation cutoff above which a checkpoint is degenerate


def load(tag, name):
    p = os.path.join(R, tag, name)
    return json.load(open(p)) if os.path.exists(p) else None


def tint(d):
    d = np.asarray(d, float)
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean() - h, d.mean() + h


D = {}
for det, name in (('gcn', 'attack_ctlreached_candendpoints.json'), ('gmedn', 'attack_ptfrozen_ctlreached_candendpoints.json')):
    for s in range(10):
        D[det, s] = load('L_entente_%s_s%d' % (det, s), name)
C = {s: load('L_entente_gmedn_s%d' % s, 'attack_ptcausal_ctlreached_candendpoints.json') for s in range(10)}


def alert(d):
    c = d['clean']
    # alert rate over all test edges = (FP + TP) / n; FPR dominates because malicious edges are 0.5% of edges
    return c['FPR']


def ok(det, s):
    return alert(D[det, s]) <= RULE


f = lambda x: '%.1f' % (100 * x)
rows = []
for s in range(10):
    g, m = D['gcn', s], D['gmedn', s]
    cells = [str(s)]
    for det, d in (('gcn', g), ('gmedn', m)):
        fpr = '%.1f' % (100 * d['clean']['FPR'])
        if not ok(det, s):
            fpr += '$^\\dagger$'
        cells += [fpr, f(d['clean']['SR']), f(d['b1']['SR']), f(d['b10']['SR'])]
    # bold the lower miss rate under attack
    for i_g, i_m in ((3, 7), (4, 8)):
        a, b = float(cells[i_g]), float(cells[i_m])
        if b < a:
            cells[i_m] = '$\\mathbf{%s}$' % cells[i_m]
        elif a < b:
            cells[i_g] = '$\\mathbf{%s}$' % cells[i_g]
    cells.append(f(C[s]['b10']['SR']) if C[s] and 'b10' in C[s] else '--')
    rows.append(' & '.join(cells) + ' \\\\')
print('\n'.join(rows))


def summ(det, seeds, key):
    return [100 * D[det, s][key]['SR'] for s in seeds]


allS = list(range(10))
for lab, fun in (('median all', lambda det: allS), ('mean passing', lambda det: [s for s in allS if ok(det, s)])):
    cells = [lab]
    for det in ('gcn', 'gmedn'):
        S = fun(det)
        agg = np.median if lab.startswith('median') else np.mean
        fp = [100 * D[det, s]['clean']['FPR'] for s in S]
        cells += ['%.1f' % agg(fp)] + ['%.1f' % agg(summ(det, S, k)) for k in ('clean', 'b1', 'b10')]
    print(' & '.join(cells), '  seeds gcn', [s for s in allS if ok('gcn', s)], 'gmedn', [s for s in allS if ok('gmedn', s)])

for k in ('clean', 'b1', 'b10'):
    gap = [100 * (D['gcn', s][k]['SR'] - D['gmedn', s][k]['SR']) for s in allS]
    lo, hi = tint(gap)
    print('gap GCN-GMedT %s all10: mean %.1f median %.1f CI %.1f..%.1f range %.1f..%.1f pos %d' % (
        k, np.mean(gap), np.median(gap), lo, hi, min(gap), max(gap), sum(x > 0 for x in gap)))
for det in ('gcn', 'gmedn'):
    rise = [100 * (D[det, s]['b10']['SR'] - D[det, s]['clean']['SR']) for s in allS]
    print(det, 'rise b10 all10 mean %.1f median %.1f CI %.1f..%.1f range %.1f..%.1f' % (
        np.mean(rise), np.median(rise), *tint(rise), min(rise), max(rise)))
    fl = [100 * max(D[det, s][b].get('inj_flag_rate', 0) for b in ('b1', 'b5', 'b10') if b in D[det, s]) for s in allS]
    flp = [x for s, x in zip(allS, fl) if ok(det, s)]
    print(det, 'max flag over budgets per seed', [round(x, 2) for x in fl], 'passing max %.2f' % max(flp))
    fpr = [100 * D[det, s]['clean']['FPR'] for s in allS if ok(det, s)]
    print(det, 'passing FPR range %.2f..%.2f' % (min(fpr), max(fpr)))
both = [s for s in allS if ok('gcn', s) and ok('gmedn', s)]
cc = [100 * (D['gmedn', s]['clean']['SR'] - D['gcn', s]['clean']['SR']) for s in both]
print('clean cost GMedT-GCN on both-pass seeds', both, [round(x, 1) for x in cc], 'mean %.1f median %.1f' % (np.mean(cc), np.median(cc)))
cs = [s for s in allS if C[s]]
print('causal seeds', cs, [round(100 * C[s]['b10']['SR'], 1) for s in cs])
