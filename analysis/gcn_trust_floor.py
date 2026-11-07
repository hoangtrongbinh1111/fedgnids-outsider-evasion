"""GCN + plug-in trust with small trust floors, and gradient-free checks of GMed-T."""
import json
import os

import numpy as np
from scipy import stats

R = os.environ.get('RONA_EXPS', 'Exps/rona') + '/'


def load(tag, name):
    p = os.path.join(R, tag, name)
    return json.load(open(p)) if os.path.exists(p) else None


def tint(d):
    d = np.asarray(d, float)
    if len(d) < 2:
        return float('nan'), float('nan')
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean() - h, d.mean() + h


def tpr_at(y, p, fpr):
    neg = np.sort(p[~y])[::-1]
    k = max(int(np.floor(fpr * len(neg))) - 1, 0)
    thr = neg[k]
    return float((p[y] > thr).mean())


def replay_tpr(tag, prefix, plan):
    fn = os.path.join(R, tag, '%s_%s.npz' % (prefix, plan))
    if not os.path.exists(fn):
        return None
    z = np.load(fn)
    keep = ~z['inj']
    y, p = z["y"][keep].astype(bool), -z["p"][keep].astype(float)  # anomaly score: low edge probability
    return tpr_at(y, p, 0.001), tpr_at(y, p, 0.01)


print('== GCN + plug-in trust (frozen), tau0 sweep; GMed-T reference (tau0=0.1)')
ref = {s: load('F_entente_gmedn_s%d' % s, 'attack_ptfrozen.json') for s in range(10)}
for tau in ('0.01', '0.02', '0.05', '0.1'):
    name = 'attack_ptfrozen.json' if tau == '0.1' else 'attack_ptfrozen_t%s_c3.json' % tau
    D = {s: load('F_entente_gcn_s%d' % s, name) for s in range(10)}
    S = [s for s in range(10) if D[s] and 'b10' in D[s]]
    if not S:
        print('tau0=%s: no results' % tau)
        continue
    row = []
    for k in ('clean', 'b1', 'b10'):
        sr = [100 * D[s][k]['SR'] for s in S]
        ap = [D[s][k]['AP'] for s in S]
        fp = [100 * D[s][k]['FPR'] for s in S]
        row.append('%s SR %.1f+-%.1f AP %.3f FPR %.2f' % (k, np.mean(sr), np.std(sr), np.mean(ap), np.mean(fp)))
    print('GCN+trust tau0=%s seeds %s' % (tau, S))
    print('   ' + ' | '.join(row))
    rise = [100 * (D[s]['b10']['SR'] - D[s]['clean']['SR']) for s in S]
    print('   rise b10: mean %.1f max %.1f per-seed %s' % (np.mean(rise), max(rise), [round(x, 1) for x in rise]))
    # paired vs GMed-T (same seeds)
    for k in ('clean', 'b10'):
        d_sr = [100 * (D[s][k]['SR'] - ref[s][k]['SR']) for s in S]
        d_ap = [D[s][k]['AP'] - ref[s][k]['AP'] for s in S]
        lo, hi = tint(d_ap)
        print('   %s: SR(GCN+T) - SR(GMedT) mean %.1f | AP diff mean %.3f CI %.3f..%.3f, GMedT higher on %d/%d' % (
            k, np.mean(d_sr), np.mean(d_ap), lo, hi, sum(x < 0 for x in d_ap), len(S)))
    if tau != '0.1':
        tp = {k: [] for k in ('clean', 'b10')}
        for s in S:
            tag = 'F_entente_gcn_s%d' % s
            c = replay_tpr(tag, 'replayt%s' % tau, 'clean')
            a = replay_tpr(tag, 'replayt%s' % tau, 'plan_b10_ptfrozen_t%s_c3' % tau)
            if c and a:
                tp['clean'].append(c)
                tp['b10'].append(a)
        for k in tp:
            if tp[k]:
                x = np.array(tp[k])
                print('   TPR@0.1%%/1%% %s (n=%d): %.2f+-%.2f / %.2f+-%.2f' % (k, len(x), x[:, 0].mean(), x[:, 0].std(), x[:, 1].mean(), x[:, 1].std()))

print('\n== gradient-free (greedy) vs PGD for GMed-T')
for label, gname, pname, key in (('eps=0.5 b=10', 'attack_ptfrozen_greedy_b10.json', 'attack_ptfrozen.json', 'b10'),
                                  ('eps=1 b=1', 'attack_ptfrozen_ew1_greedy.json', 'attack_ptfrozen_ew1.json', 'b1'),
                                  ('eps=1 b=10', 'attack_ptfrozen_ew1_greedy_b10.json', 'attack_ptfrozen_ew1.json', 'b10')):
    g, p, ss = [], [], []
    for s in range(10):
        G, P = load('F_entente_gmedn_s%d' % s, gname), load('F_entente_gmedn_s%d' % s, pname)
        if G and P and key in G and key in P:
            g.append(100 * G[key]['SR']); p.append(100 * P[key]['SR']); ss.append(s)
    if ss:
        g, p = np.array(g), np.array(p)
        mx = np.maximum(g, p)
        print('%-12s seeds %s\n   GF %s\n   PGD %s\n   GF mean %.1f PGD mean %.1f | worst-of-both mean %.1f | GF-PGD max %.1f' % (
            label, ss, np.round(g, 1).tolist(), np.round(p, 1).tolist(), g.mean(), p.mean(), mx.mean(), (g - p).max()))
lanl = [s for s in range(10) if load('L_entente_gmedn_s%d' % s, 'attack_ptfrozen_ctlreached_greedy.json')]
print('\nLANL greedy done seeds:', lanl)
