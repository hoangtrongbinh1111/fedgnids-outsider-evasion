"""Print the markdown tables of the OpTC replay analysis from optc_replay.json and lanl_table.md.
    python analysis/optc_replay_tables.py
"""
import json
import os
import re

H = os.path.dirname(os.path.abspath(__file__))
J = json.load(open(os.path.join(H, 'optc_replay.json')))
PS, SM = J['per_seed'], J['summary']
SEEDS = range(10)
NAME = {'GCN': 'ENTENTE-GCN', 'GMedT': 'GMed-T'}
CONDS = ['clean', 'b1', 'b10']
CL = {'clean': 'clean', 'b1': 'b=1', 'b10': 'b=10'}


def f(t, d=1):
    return '%.*f ± %.*f' % (d, t[0], d, t[1])


T = {}
L = ['| Detector | Condition | All windows | Near-empty (≤10 edges) | range over seeds | Populated (>10 edges) | range over seeds |',
     '|---|---|---|---|---|---|---|']
for m in NAME:
    for c in CONDS:
        S = SM['%s/%s' % (m, c)]
        L.append('| %s | %s | %s | %s | %.1f–%.1f | %s | %.1f–%.1f |' % (
            NAME[m], CL[c], f(S['miss']), f(S['miss_near']), S['miss_near'][3], S['miss_near'][4], f(S['miss_pop']), S['miss_pop'][3], S['miss_pop'][4]))
T['T1_SUMMARY'] = '\n'.join(L)

L = ['| Detector | Condition | Stratum | ' + ' | '.join('s%d' % s for s in SEEDS) + ' |', '|---|---|---|' + '---|' * 10]
for m in NAME:
    for c in CONDS:
        for k, lab in (('miss', 'all'), ('miss_near', 'near-empty'), ('miss_pop', 'populated')):
            L.append('| %s | %s | %s | ' % (NAME[m], CL[c], lab) + ' | '.join('%.1f' % PS['%s/%s/s%d' % (m, c, s)][k] for s in SEEDS) + ' |')
T['T1_SEEDS'] = '\n'.join(L)

L = ['| Detector | Condition | 810 (1,080 edges) | 805 (137) | 813 (1) | 810 near-empty (989) | 810 populated (91) |', '|---|---|---|---|---|---|---|']
for m in NAME:
    for c in CONDS:
        S = SM['%s/%s' % (m, c)]
        L.append('| %s | %s | %s | %s | %s | %s | %s |' % (NAME[m], CL[c], f(S['miss_dst810']), f(S['miss_dst805']), f(S['miss_dst813']),
                                                       f(S['miss_near_dst810']), f(S['miss_pop_dst810'])))
T['T2_SUMMARY'] = '\n'.join(L)
L = ['| Detector | Condition | Host | ' + ' | '.join('s%d' % s for s in SEEDS) + ' |', '|---|---|---|' + '---|' * 10]
for m in NAME:
    for c in CONDS:
        for dd in (810, 805, 813):
            L.append('| %s | %s | %d | ' % (NAME[m], CL[c], dd) + ' | '.join('%.1f' % PS['%s/%s/s%d' % (m, c, s)]['miss_dst%d' % dd] for s in SEEDS) + ' |')
T['T2_SEEDS'] = '\n'.join(L)

L = ['| Contrast (points) | Mean | SD | **t-interval 95% (df 9)** | Seed bootstrap 95% (for comparison) | Seeds +/−/0 | Exact sign test p (two-sided) | Host 810 | Host 805 | Host 813 | Near-empty / populated |',
     '|---|---|---|---|---|---|---|---|---|---|---|']
for k, r in J['contrasts'].items():
    dest = r['dest']
    ds = ['%.1f' % dest[x] if dest.get(x) is not None else '–' for x in ('810', '805', '813')]
    st = '–' if not r['strata'] else '%.1f / %.1f' % (r['strata']['near'], r['strata']['pop'])
    L.append('| %s | %.2f | %.2f | **[%.1f, %.1f]** | [%.1f, %.1f] | %d/%d/%d | %.4f | %s | %s | %s | %s |' % (
        k, r['mean'], r['sd'], r['t95'][0], r['t95'][1], r['seed_boot95'][0], r['seed_boot95'][1], r['seeds_pos'], r['seeds_neg'],
        r['seeds_zero'], r['sign_p_two_sided'], ds[0], ds[1], ds[2], st))
T['T3'] = '\n'.join(L)
L = ['| Contrast | ' + ' | '.join('s%d' % s for s in SEEDS) + ' |', '|---|' + '---|' * 10]
for k, r in J['contrasts'].items():
    L.append('| %s | ' % k + ' | '.join('%.2f' % x for x in r['per_seed']) + ' |')
T['T3_SEEDS'] = '\n'.join(L)

L = ['| Detector | Condition | TPR@1% FPR | TPR@0.1% FPR | AP | Cutoff FPR % mean (min–max) | Miss at cutoff |', '|---|---|---|---|---|---|---|']
for m in NAME:
    for c in CONDS:
        S = SM['%s/%s' % (m, c)]
        L.append('| %s | %s | %s | %s | %s | %.2f (%.2f–%.2f) | %s |' % (NAME[m], CL[c], f(S['TPR1'], 3), f(S['TPR01'], 3), f(S['AP'], 3),
                                                                   S['FPR_cut'][0], S['FPR_cut'][3], S['FPR_cut'][4], f(S['miss'])))
T['T4_SUMMARY'] = '\n'.join(L)
L = ['| Detector | Condition | Metric | ' + ' | '.join('s%d' % s for s in SEEDS) + ' |', '|---|---|---|' + '---|' * 10]
for m in NAME:
    for c in CONDS:
        for k, lab, fm in (('TPR1', 'TPR@1%', '%.3f'), ('TPR01', 'TPR@0.1%', '%.3f'), ('FPR_cut', 'cutoff FPR %', '%.2f')):
            L.append('| %s | %s | %s | ' % (NAME[m], CL[c], lab) + ' | '.join(fm % PS['%s/%s/s%d' % (m, c, s)][k] for s in SEEDS) + ' |')
T['T4_SEEDS'] = '\n'.join(L)

L = ['| Fused detector | Condition | AP | TPR@1% | TPR@0.1% | Miss at the base detector\'s cutoff FPR | Base detector miss at its cutoff |', '|---|---|---|---|---|---|---|']
for m in NAME:
    for c in CONDS:
        S = J['fusion']['N2+%s/%s' % (m, c)]['summary']
        L.append('| N2+%s | %s | %s | %s | %s | %s | %s |' % (NAME[m], CL[c], f(S['AP'], 3), f(S['TPR1'], 3), f(S['TPR01'], 3),
                                                         f(S['miss_at_base_FPR']), f(S['base_miss_at_cut'])))
T['T5_FUSION'] = '\n'.join(L)
L = ['| Fused detector | Condition | Metric | ' + ' | '.join('s%d' % s for s in SEEDS) + ' |', '|---|---|---|' + '---|' * 10]
for m in ('GMedT',):
    for c in CONDS:
        rows = J['fusion']['N2+%s/%s' % (m, c)]['per_seed']
        for k, lab, fm in (('TPR1', 'TPR@1%', '%.3f'), ('TPR01', 'TPR@0.1%', '%.3f'), ('miss_at_base_FPR', 'miss at GMed-T cutoff FPR', '%.1f')):
            L.append('| N2+%s | %s | %s | ' % (NAME[m], CL[c], lab) + ' | '.join(fm % r[k] for r in rows) + ' |')
T['T5_FUSION_SEEDS'] = '\n'.join(L)

n2 = J['N2']
L = ['| N2 scenario | AUC | AP (50 random tie-breaks) | TPR@1% | TPR@0.1% | FPR needed for TPR 0.9 | FPR needed for TPR 1.0 |', '|---|---|---|---|---|---|---|',
     '| standard (paper) | %.3f | %.3f | %.3f | %.3f | %.2f%% | %.2f%% |' % (n2['AUC'], n2['AP_tiebreak50'], n2['TPR1'], n2['TPR01'],
                                                                           100 * n2['FPR_at_TPR']['0.9'], 100 * n2['FPR_at_TPR']['1.0'])]
for k, v in J['N2_familiar'].items():
    if not isinstance(v, dict):
        continue
    L.append('| familiar: %s | %.3f | %.3f | %.3f | %.3f | %.2f%% | %.2f%% |' % (k, v['AUC'], v['AP_tiebreak50'], v['TPR1'], v['TPR01'],
                                                                             100 * v['FPR_at_TPR']['0.9'], 100 * v['FPR_at_TPR']['1.0']))
T['T5_N2'] = '\n'.join(L)
L = ['| GMed-T familiar replay (seeds 0–4) | TPR@1% | TPR@0.1% | AP | Miss at cutoff |', '|---|---|---|---|---|']
for c in CONDS:
    S = J['GMedT_familiar_s0_4'][c]
    L.append('| %s | %s | %s | %s | %s |' % (CL[c], f(S['TPR1'], 3), f(S['TPR01'], 3), f(S['AP'], 3), f(S['miss'])))
T['T5_FAM_GMEDT'] = '\n'.join(L)

lanl = open(os.path.join(H, 'lanl_table.md'), encoding='utf8').read().split('\n', 2)[2]
T['T6_LANL'] = lanl.strip()
T['COUNTS'] = json.dumps(J['counts'])

for k, v in T.items():
    print('### ' + k)
    print(v)
    print()
