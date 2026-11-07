"""Rows of the federated vs single-silo table for the centralized detectors (C_sub_*, seeds 0-2), silo 3 view, with the same
quantities as the federated rows, plus per-seed paired TPR@0.1% fed vs central."""
import json, os
import numpy as np
R = os.environ.get('RONA_EXPS', 'Exps/rona')


def tpr(f, q):
    r = np.load(f); keep = ~r['inj'].astype(bool); p, y = r['p'][keep], r['y'][keep]
    return float((p[y] <= np.quantile(p[~y], q)).mean())


for agg, pre in (('gcn', ''), ('gmedn', '_ptfrozen')):
    for lab in ('F_sub', 'C_sub', 'L_sub3'):
        tags = ['%s_%s_s%d' % (lab, agg, s) for s in range(3)]
        d = [json.load(open(os.path.join(R, t, 'attack%s_c3.json' % pre))) for t in tags]
        cl = [tpr(os.path.join(R, t, 'replay_c3_clean.npz'), q) for t in tags for q in (0.001, 0.01)]
        ad = [tpr(os.path.join(R, t, 'replay_c3_plan_b10%s_c3.npz' % pre), q) for t in tags for q in (0.001, 0.01)]
        print('%s %-6s SR %.1f %.1f %.1f per %s flag %.0f AP %.3f FPR %s | T01 %.2f %.2f T1 %.2f %.2f | T01 per seed %s' % (
            agg, lab, *[100 * np.mean([x[k]['SR'] for x in d]) for k in ('clean', 'b1', 'b10')],
            '/'.join('%.1f' % (100 * x['b10']['SR']) for x in d), 100 * np.mean([x['b10']['inj_flag_rate'] for x in d]),
            np.mean([x['clean']['AP'] for x in d]), '/'.join('%.2f' % (100 * x['clean']['FPR']) for x in d),
            np.mean(cl[0::2]), np.mean(ad[0::2]), np.mean(cl[1::2]), np.mean(ad[1::2]),
            '/'.join('%.2f' % v for v in cl[0::2])))
