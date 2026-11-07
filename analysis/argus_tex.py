"""LaTeX rows for the second-encoder table (Argus encoder of the ENTENTE code).
SR (%) from the attack JSONs at each detector's own cutoff, AP from the clean attack run, TPR from
the replays of the PGD plans (anomaly score = -p, injected edges removed). 'stronger' = per-seed
max of PGD and the gradient-free attack at b=10. Prints means (+- std where useful), per-seed
values and paired seed-level t-intervals used in the text."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summary_core as S  # noqa: E402  (prints its own summary first)

print('\n\n######## argus_tex')
SEEDS = range(5)


def g(tag, name, key, field='SR', scale=100):
    d = S.js(tag, name)
    return scale * d[key][field] if d and key in d else None


def stronger(tag, pgd, gf):
    a, b = g(tag, pgd, 'b10'), g(tag, gf, 'b10')
    v = [x for x in (a, b) if x is not None]
    return max(v) if v else None


def tpr(tag, stem, k='t1'):
    r = S.rep(tag, stem)
    return r[k] if r else None


ROWS = [
    # label, tag, attack json, greedy json, heavy json, replay stems (clean, b10, heavy b10)
    ('ENTENTE-GCN', 'A_gcn_s%d', 'attack.json', None, None,
     ('replay_clean', 'replay_plan_b10', None)),
    ('gmedn, no trust', 'A_gmedn_s%d', 'attack.json', None, None, (None, None, None)),
    ('GCN + trust, $\\tau_0=0.1$', 'A_gcn_s%d', 'attack_ptfrozen.json', None, None, (None, None, None)),
    ('GCN + trust, $\\tau_0=0.01$', 'A_gcn_s%d', 'attack_ptfrozen_t0.01_c3.json',
     'attack_ptfrozen_t0.01_greedy_b10.json', 'attack_ptfrozen_ew1_t0.01_c3.json',
     ('replayt0.01_clean', 'replayt0.01_plan_b10_ptfrozen_t0.01_c3',
      'replayew1t0.01_plan_b10_ptfrozen_ew1_t0.01_c3')),
    ('\\ours{}', 'A_gmedn_s%d', 'attack_ptfrozen.json', 'attack_ptfrozen_greedy_b10.json',
     'attack_ptfrozen_ew1.json',
     ('replaypt_clean', 'replaypt_plan_b10_ptfrozen', 'replayew1_plan_b10_ptfrozen_ew1')),
]


def m(v, d=1, pm=False):
    v = [x for x in v if x is not None]
    if not v:
        return '--'
    f = '%.' + str(d) + 'f'
    s = f % np.mean(v)
    if pm and len(v) > 1:
        s += '\\pm' + f % np.std(v, ddof=1)
    return '$' + s + '$'


def tp(v):
    v = [x for x in v if x is not None]
    return ('$.%02d$' % round(100 * np.mean(v))) if v else '--'


per = {}
print('\n% --- table rows (means over the seeds that have the value)')
for lab, pat, atk, gf, hv, (rc, rb, rh) in ROWS:
    T = [pat % s for s in SEEDS]
    n = sum(S.js(t, atk) is not None for t in T)
    ap = [g(t, atk, 'clean', 'AP', 1) for t in T]
    c = [g(t, atk, 'clean') for t in T]
    b1 = [g(t, atk, 'b1') for t in T]
    b10 = [g(t, atk, 'b10') for t in T]
    st = [stronger(t, atk, gf) if gf else None for t in T]
    h = [g(t, hv, 'b10') if hv else None for t in T]
    t_c = [tpr(t, rc) if rc else None for t in T]
    t_b = [tpr(t, rb) if rb else None for t in T]
    t_h = [tpr(t, rh) if rh else None for t in T]
    u_b = [tpr(t, rb, 't10') if rb else None for t in T]
    per[lab] = dict(c=c, b10=b10, st=st, h=h, t_c=t_c, t_b=t_b, t_h=t_h)
    print('%s & %d & %s & %s & %s & %s & %s & %s & %s & %s & %s & %s \\\\' % (
        lab, n, m(ap, 3, True).replace('$0.', '$.').replace('\\pm0.', '\\pm.'), m(c, 1, True),
        m(b1), m(b10), m(st), m(h), tp(t_c), tp(t_b), tp(t_h), tp(u_b)))
    print('%%   n per column: tpr clean %d, b10 %d, heavy %d, stronger %d' % (
        sum(x is not None for x in t_c), sum(x is not None for x in t_b),
        sum(x is not None for x in t_h), sum(x is not None for x in st)))

print('\n% --- per-seed rows: clean / b=10 stronger (or PGD) / heavy, SR %')
for lab in ('ENTENTE-GCN', 'GCN + trust, $\\tau_0=0.01$', '\\ours{}'):
    p = per[lab]
    cells = []
    for s in SEEDS:
        att = p['st'][s] if p['st'][s] is not None else p['b10'][s]
        f = lambda x: '--' if x is None else '%.1f' % x
        cells.append('$%s$ / $%s$ / $%s$' % (f(p['c'][s]), f(att), f(p['h'][s])))
    print('%s & %s \\\\' % (lab, ' & '.join(cells)))


def pair(a, b, name):
    S_ = [s for s in SEEDS if a[s] is not None and b[s] is not None]
    d = [a[s] - b[s] for s in S_]
    if len(d) < 2:
        return
    lo, hi = S.tint(d)
    print('%-40s n=%d mean %+.2f CI %+.2f..%+.2f, a>b on %d, a<b on %d' % (
        name, len(d), np.mean(d), lo, hi, sum(x > 0 for x in d), sum(x < 0 for x in d)))


print('\n# paired differences (seed-level 95% t-intervals)')
G, M, L = per['ENTENTE-GCN'], per['\\ours{}'], per['GCN + trust, $\\tau_0=0.01$']
pair(G['c'], M['c'], 'GCN - GMed-T clean SR')
pair(G['b10'], M['st'], 'GCN(PGD) - GMed-T(stronger) b10 SR')
pair(M['st'], L['st'], 'GMed-T - lowfloor stronger b10 SR')
pair(M['h'], L['h'], 'GMed-T - lowfloor heavy b10 SR')
pair(M['t_c'], L['t_c'], 'GMed-T - lowfloor TPR.1% clean')
pair(M['t_b'], L['t_b'], 'GMed-T - lowfloor TPR.1% b10')
pair(M['t_h'], L['t_h'], 'GMed-T - lowfloor TPR.1% heavy')
pair(M['t_b'], G['t_b'], 'GMed-T - GCN TPR.1% b10')
