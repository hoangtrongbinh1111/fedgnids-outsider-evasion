"""Model-free baseline and centralized detectors.

1. Model-free baseline (--random 1): missed malicious edges (SR %) at b = 1 / 10 and flagged covering edges at
   b = 10, uniform over all hosts ('all') or over the endpoints of the window's malicious edges ('endpoints'),
   against the white-box PGD plans, for the main OpTC setting (seeds 0-9) and silo 3 of the four-silo partition
   (seeds 0-4).
2. Centralized detectors on the four-silo partition (C_sub_*, seeds 0-2) in silo 3's view, next to the federated
   (F_sub_*) and single-silo (L_sub3_*) detectors: SR, AP, TPR at 0.1 % / 1 % FPR, FPR per silo.
"""
import json
import os

import numpy as np

R = os.environ.get('RONA_EXPS', 'Exps/rona')
AGGS = (('gcn', '', 'ENTENTE-GCN'), ('gmedn', '_ptfrozen', 'GMed-T'))


def js(tag, name):
    f = os.path.join(R, tag, name)
    return json.load(open(f)) if os.path.exists(f) else None


def ms(v):
    v = [x for x in v if x is not None]
    if not v:
        return '--'
    return '%.1f (%.1f-%.1f, n=%d)' % (np.mean(v), min(v), max(v), len(v))


def model_free():
    print('== 1. model-free baseline: SR b1 | SR b10 | flag b10 (mean (min-max, n))')
    for setting, seeds, csuf in (('F_entente', range(10), ''), ('F_sub', range(5), '_c3')):
        for agg, pre, name in AGGS:
            print('--', setting, name)
            for label, fn in (('PGD white-box', 'attack%s%s.json' % (pre, csuf)),
                              ('random, all hosts', 'attack%s%s_rand.json' % (pre, csuf)),
                              ('random, endpoints', 'attack%s%s_candendpoints_rand.json' % (pre, csuf))):
                d = [js('%s_%s_s%d' % (setting, agg, s), fn) for s in seeds]
                d = [x for x in d if x]
                if not d:
                    print('   %-18s missing' % label)
                    continue
                print('   %-18s clean %s | b1 %s | b10 %s | flag %s' % (
                    label, ms([100 * x['clean']['SR'] for x in d]), ms([100 * x['b1']['SR'] for x in d]),
                    ms([100 * x['b10']['SR'] for x in d]), ms([100 * x['b10']['inj_flag_rate'] for x in d])))


def tpr_at(f, fpr):
    if not os.path.exists(f):
        return None
    r = np.load(f)
    keep = ~r['inj'].astype(bool)
    p, y = r['p'][keep], r['y'][keep]
    return float((p[y] <= np.quantile(p[~y], fpr)).mean())


def silo_fpr(tag, k):
    f = os.path.join(R, tag, 'replay_c%d_clean.npz' % k)
    if not os.path.exists(f):
        return None
    r = np.load(f)
    ben = ~r['y'] & ~r['inj'].astype(bool)
    return 100 * float((r['p'][ben] <= float(r['cutoff'])).mean())


def central():
    print('\n== 2. federated vs centralized vs silo 3 alone, silo 3 view, seeds 0-2')
    for agg, pre, name in AGGS:
        print('--', name)
        for label, pat in (('federated', 'F_sub_%s_s%d'), ('centralized', 'C_sub_%s_s%d'), ('silo 3 alone', 'L_sub3_%s_s%d')):
            tags = [pat % (agg, s) for s in range(3)]
            d = [js(t, 'attack%s_c3.json' % pre) for t in tags]
            ok = [(t, x) for t, x in zip(tags, d) if x]
            if not ok:
                print('   %-13s missing' % label)
                continue
            rep = lambda t, n: os.path.join(R, t, n)
            t01c = [tpr_at(rep(t, 'replay_c3_clean.npz'), 0.001) for t, _ in ok]
            t01a = [tpr_at(rep(t, 'replay_c3_plan_b10%s_c3.npz' % pre), 0.001) for t, _ in ok]
            t1c = [tpr_at(rep(t, 'replay_c3_clean.npz'), 0.01) for t, _ in ok]
            t1a = [tpr_at(rep(t, 'replay_c3_plan_b10%s_c3.npz' % pre), 0.01) for t, _ in ok]
            f2 = lambda v: '/'.join('--' if x is None else '%.2f' % x for x in v)
            print('   %-13s SR clean %s | b10 %s | AP %s' % (
                label, ms([100 * x['clean']['SR'] for _, x in ok]), ms([100 * x['b10']['SR'] for _, x in ok]),
                f2([x['clean']['AP'] for _, x in ok])))
            print('   %-13s TPR@0.1%% clean %s b10 %s | TPR@1%% clean %s b10 %s' % ('', f2(t01c), f2(t01a), f2(t1c), f2(t1a)))
            if label != 'silo 3 alone':
                print('   %-13s FPR per silo %s' % ('', ' | '.join(
                    's%d %s' % (k, f2([None if v is None else v / 100 for v in [silo_fpr(t, k) for t in tags]]))
                    for k in range(4))))


if __name__ == '__main__':
    model_free()
    central()
