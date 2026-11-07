"""Second architecture (Argus encoder), alternative event weights and cleared gradients on five
seeds, and the LANL gradient-free attack on all seeds. Prints whatever has finished.
Also imported by other scripts for its helpers (js, sr, rep, tpr_at, tint, block, paired).

Miss rate SR from the attack JSONs (fraction of malicious edges above the cutoff), TPR at fixed FPR
from the replays (anomaly score = -p, injected edges removed). Paired seed-level t-intervals."""
import json
import os

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score

R = os.environ.get('RONA_EXPS', 'Exps/rona') + '/'


def js(tag, name):
    fn = os.path.join(R, tag, name)
    return json.load(open(fn)) if os.path.exists(fn) else None


def tpr_at(y, a, fpr):
    neg = np.sort(a[~y])[::-1]
    k = max(int(np.floor(fpr * len(neg))) - 1, 0)
    return float((a[y] > neg[k]).mean())


def rep(tag, stem):
    fn = os.path.join(R, tag, stem + '.npz')
    if not os.path.exists(fn):
        return None
    z = np.load(fn)
    keep = ~z['inj'].astype(bool)
    y, p = z['y'][keep].astype(bool), z['p'][keep].astype(float)
    a = -p
    return dict(AP=float(average_precision_score(y, a)), t1=tpr_at(y, a, 0.001), t10=tpr_at(y, a, 0.01))


def tint(d):
    d = np.asarray(d, float)
    if len(d) < 2:
        return np.nan, np.nan
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean() - h, d.mean() + h


def sr(tag, name, key):
    d = js(tag, name)
    return 100 * d[key]['SR'] if d and key in d else None


def fmt(v):
    return '  -- ' if v is None else '%5.1f' % v


def block(title, rows, seeds, keys=('clean', 'b1', 'b10')):
    """rows: list of (label, tag pattern, json name). Prints per-seed and mean SR."""
    print('\n== %s (miss rate %%)' % title)
    out = {}
    for label, pat, name in rows:
        vals = {k: {s: sr(pat % s, name, k) for s in seeds} for k in keys}
        out[label] = vals
        means = []
        for k in keys:
            v = [x for x in vals[k].values() if x is not None]
            means.append('%s %s (n=%d)' % (k, '%5.1f' % np.mean(v) if v else '  -- ', len(v)))
        print('%-24s %s' % (label, ' | '.join(means)))
        for k in keys:
            print('   %-6s %s' % (k, ' '.join(fmt(vals[k][s]) for s in seeds)))
    return out


def paired(out, a, b, k, seeds):
    S = [s for s in seeds if out[a][k][s] is not None and out[b][k][s] is not None]
    if not S:
        return
    d = [out[a][k][s] - out[b][k][s] for s in S]
    lo, hi = tint(d)
    print('   %s - %s @%s: n=%d mean %+.1f CI %+.1f..%+.1f, a>b on %d seeds, min %+.1f' % (
        a, b, k, len(S), np.mean(d), lo, hi, sum(x > 0 for x in d), min(d)))


def tpr_block(title, rows, seeds):
    print('\n== %s (AP / TPR@0.1%% / TPR@1%%, means)' % title)
    for label, pat, stems in rows:
        cells = []
        for st in stems:
            m = [rep(pat % s, st) for s in seeds]
            m = [x for x in m if x]
            if m:
                cells.append('%s AP %.3f .1%% %.2f 1%% %.2f (n=%d)' % (
                    st.split('_', 1)[1] if '_' in st else st, np.mean([x['AP'] for x in m]),
                    np.mean([x['t1'] for x in m]), np.mean([x['t10'] for x in m]), len(m)))
        print('%-24s %s' % (label, ' | '.join(cells) or '--'))


# ---------------------------------------------------------------- Argus encoder, seeds 0-4
S5 = range(5)
e5 = block('Argus encoder', [
    ('Argus-GCN', 'A_gcn_s%d', 'attack.json'),
    ('Argus GMed-T', 'A_gmedn_s%d', 'attack_ptfrozen.json'),
    ('Argus gmedn no trust', 'A_gmedn_s%d', 'attack.json'),
    ('Argus GCN+trust .1', 'A_gcn_s%d', 'attack_ptfrozen.json'),
    ('Argus GCN+trust .01', 'A_gcn_s%d', 'attack_ptfrozen_t0.01_c3.json'),
    ('Argus GMed-T heavy', 'A_gmedn_s%d', 'attack_ptfrozen_ew1.json'),
    ('Argus GCN+tr.01 heavy', 'A_gcn_s%d', 'attack_ptfrozen_ew1_t0.01_c3.json'),
], S5)
gf01 = {s: sr('A_gcn_s%d' % s, 'attack_ptfrozen_t0.01_greedy_b10.json', 'b10') for s in S5}
print('   GCN+trust .01 gradient-free b10:', ' '.join(fmt(gf01[s]) for s in S5))
w01 = {s: max(x for x in (gf01[s], e5['Argus GCN+trust .01']['b10'][s]) if x is not None)
       for s in S5 if e5['Argus GCN+trust .01']['b10'][s] is not None}
if w01:
    print('   GCN+trust .01 stronger of PGD/GF b10: %s mean %.1f' % (' '.join(fmt(w01[s]) for s in w01),
                                                                   np.mean(list(w01.values()))))
for k in ('clean', 'b1', 'b10'):
    paired(e5, 'Argus-GCN', 'Argus GMed-T', k, S5)
gf = {s: sr('A_gmedn_s%d' % s, 'attack_ptfrozen_greedy_b10.json', 'b10') for s in S5}
print('   GMed-T gradient-free b10:', ' '.join(fmt(gf[s]) for s in S5))
worst = {s: max(x for x in (gf[s], e5['Argus GMed-T']['b10'][s]) if x is not None)
         for s in S5 if e5['Argus GMed-T']['b10'][s] is not None}
if worst:
    print('   GMed-T stronger of PGD/GF b10: %s mean %.1f' % (' '.join(fmt(worst[s]) for s in worst),
                                                            np.mean(list(worst.values()))))
    S = [s for s in worst if e5['Argus-GCN']['b10'][s] is not None]
    d = [e5['Argus-GCN']['b10'][s] - worst[s] for s in S]
    if d:
        lo, hi = tint(d)
        print('   GCN(PGD) - GMed-T(stronger) b10: n=%d mean %+.1f CI %+.1f..%+.1f min %+.1f' % (
            len(d), np.mean(d), lo, hi, min(d)))
tpr_block('Argus encoder', [
    ('Argus-GCN', 'A_gcn_s%d', ['replay_clean', 'replay_plan_b1', 'replay_plan_b10']),
    ('Argus GMed-T', 'A_gmedn_s%d', ['replaypt_clean', 'replaypt_plan_b1_ptfrozen', 'replaypt_plan_b10_ptfrozen']),
    ('Argus GCN+trust .01', 'A_gcn_s%d', ['replayt0.01_clean', 'replayt0.01_plan_b1_ptfrozen_t0.01_c3',
                                          'replayt0.01_plan_b10_ptfrozen_t0.01_c3']),
    ('Argus GMed-T heavy', 'A_gmedn_s%d', ['replayew1_plan_b1_ptfrozen_ew1', 'replayew1_plan_b10_ptfrozen_ew1']),
    ('Argus GCN+tr.01 heavy', 'A_gcn_s%d', ['replayew1t0.01_plan_b1_ptfrozen_ew1_t0.01_c3',
                                            'replayew1t0.01_plan_b10_ptfrozen_ew1_t0.01_c3']),
], S5)

# ---------------------------------------------------------------- training changes: five seeds
for pre, title in (('ew', 'alternative event weights'), ('fg', 'cleared gradients + federated GRU')):
    out = block(title, [
        ('GCN', 'F_%s_gcn_s%%d' % pre, 'attack.json'),
        ('GMed-T', 'F_%s_gmedn_s%%d' % pre, 'attack_ptfrozen.json'),
    ], S5)
    for k in ('clean', 'b10'):
        paired(out, 'GCN', 'GMed-T', k, S5)
    tpr_block(title, [
        ('GCN', 'F_%s_gcn_s%%d' % pre, ['replay_clean', 'replay_plan_b10']),
        ('GMed-T', 'F_%s_gmedn_s%%d' % pre, ['replaypt_clean', 'replaypt_plan_b10_ptfrozen']),
    ], S5)

# ---------------------------------------------------------------- LANL gradient-free
print('\n== LANL GMed-T b=10: PGD (endpoints, reached) vs gradient-free (512-candidate subsample)')
for s in range(10):
    t = 'L_entente_gmedn_s%d' % s
    p = sr(t, 'attack_ptfrozen_ctlreached_candendpoints.json', 'b10')
    c = sr(t, 'attack_ptfrozen_ctlreached_candendpoints.json', 'clean')
    g = js(t, 'attack_ptfrozen_ctlreached_greedy_b10.json')
    gs = 100 * g['b10']['SR'] if g else None
    fl = 100 * g['b10']['inj_flag_rate'] if g else None
    fpr = 100 * g['clean']['FPR'] if g and 'clean' in g else None
    print('  s%d clean %s PGD %s GF %s  GF flagged %s  clean FPR %s' % (s, fmt(c), fmt(p), fmt(gs), fmt(fl), fmt(fpr)))
