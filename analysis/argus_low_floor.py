"""Low trust floor on the Argus encoder (seeds 0-4): GMed-T at tau0=0.01 vs GCN+trust at 0.01 and GMed-T at
the default floor. Miss rate (PGD light, stronger of PGD/greedy at b10, heavy) and AP/TPR from replays."""
import sys
sys.argv = ['x']
import importlib.util, io, contextlib, os
spec = importlib.util.spec_from_file_location('core', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'summary_core.py'))
core = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(core)
import numpy as np
S = range(5)
out = core.block('Argus low floor', [
    ('GMed-T .1', 'A_gmedn_s%d', 'attack_ptfrozen.json'),
    ('GMed-T .01', 'A_gmedn_s%d', 'attack_ptfrozen_t0.01_c3.json'),
    ('GCN+tr .01', 'A_gcn_s%d', 'attack_ptfrozen_t0.01_c3.json'),
    ('GMed-T .1 heavy', 'A_gmedn_s%d', 'attack_ptfrozen_ew1.json'),
    ('GMed-T .01 heavy', 'A_gmedn_s%d', 'attack_ptfrozen_ew1_t0.01_c3.json'),
    ('GCN+tr .01 heavy', 'A_gcn_s%d', 'attack_ptfrozen_ew1_t0.01_c3.json'),
], S)
for lab, tag, gfn in (('GMed-T .01', 'A_gmedn_s%d', 'attack_ptfrozen_t0.01_greedy_b10.json'),
                      ('GCN+tr .01', 'A_gcn_s%d', 'attack_ptfrozen_t0.01_greedy_b10.json'),
                      ('GMed-T .1', 'A_gmedn_s%d', 'attack_ptfrozen_greedy_b10.json')):
    gf = {s: core.sr(tag % s, gfn, 'b10') for s in S}
    w = {s: max(gf[s], out[lab]['b10'][s]) for s in S}
    out[lab]['worst'] = w
    print('%-12s GF b10 %s | stronger %s mean %.1f' % (lab, ' '.join(core.fmt(gf[s]) for s in S),
          ' '.join(core.fmt(w[s]) for s in S), np.mean(list(w.values()))))
for k in ('clean', 'b10', 'worst'):
    core.paired(out, 'GMed-T .01', 'GCN+tr .01', k, S)
    core.paired(out, 'GMed-T .01', 'GMed-T .1', k, S)
for k in ('b1', 'b10'):
    core.paired(out, 'GMed-T .01 heavy', 'GCN+tr .01 heavy', k, S)
    core.paired(out, 'GMed-T .01 heavy', 'GMed-T .1 heavy', k, S)
core.tpr_block('Argus low floor', [
    ('GMed-T .1', 'A_gmedn_s%d', ['replaypt_clean', 'replaypt_plan_b10_ptfrozen', 'replayew1_plan_b10_ptfrozen_ew1']),
    ('GMed-T .01', 'A_gmedn_s%d', ['replayt0.01_clean', 'replayt0.01_plan_b10_ptfrozen_t0.01_c3',
                                   'replayew1t0.01_plan_b10_ptfrozen_ew1_t0.01_c3']),
    ('GCN+tr .01', 'A_gcn_s%d', ['replayt0.01_clean', 'replayt0.01_plan_b10_ptfrozen_t0.01_c3',
                                 'replayew1t0.01_plan_b10_ptfrozen_ew1_t0.01_c3']),
], S)
print('\n== paired TPR@0.1% / AP, GMed-T .01 - GCN+tr .01')
for st in ('replayt0.01_clean', 'replayt0.01_plan_b10_ptfrozen_t0.01_c3', 'replayew1t0.01_plan_b10_ptfrozen_ew1_t0.01_c3'):
    a = [core.rep('A_gmedn_s%d' % s, st) for s in S]; b = [core.rep('A_gcn_s%d' % s, st) for s in S]
    for m in ('t1', 'AP', 't10'):
        d = [x[m] - y[m] for x, y in zip(a, b)]
        lo, hi = core.tint(d)
        print('  %-48s %-3s %+.3f CI %+.3f..%+.3f  a>b %d/5  a=%s b=%s' % (st, m, np.mean(d), lo, hi, sum(x > 0 for x in d),
              '/'.join('%.2f' % x[m] for x in a), '/'.join('%.2f' % y[m] for y in b)))
