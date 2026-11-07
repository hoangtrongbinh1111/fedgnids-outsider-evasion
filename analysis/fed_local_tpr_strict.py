"""TPR columns of the federated vs single-silo table, strict-rank rule of summary_core.tpr_at."""
import os, numpy as np
R = os.environ.get('RONA_EXPS', 'Exps/rona')
def tpr_at(y, a, fpr):
    neg = np.sort(a[~y])[::-1]; k = max(int(np.floor(fpr * len(neg))) - 1, 0)
    return float((a[y] > neg[k]).mean())
def rep(t, st):
    z = np.load(os.path.join(R, t, st + '.npz')); keep = ~z['inj'].astype(bool)
    y, a = z['y'][keep].astype(bool), -z['p'][keep].astype(float)
    return tpr_at(y, a, 0.001), tpr_at(y, a, 0.01)
for agg, pre in (('gcn', ''), ('gmedn', '_ptfrozen')):
    for lab in ('F_sub', 'C_sub', 'L_sub3'):
        c = [rep('%s_%s_s%d' % (lab, agg, s), 'replay_c3_clean') for s in range(3)]
        a = [rep('%s_%s_s%d' % (lab, agg, s), 'replay_c3_plan_b10%s_c3' % pre) for s in range(3)]
        print('%-5s %-6s T01 clean %.2f b10 %.2f | T1 clean %.2f b10 %.2f | T01 clean per seed %s | b10 %s' % (agg, lab,
              np.mean([x[0] for x in c]), np.mean([x[0] for x in a]), np.mean([x[1] for x in c]), np.mean([x[1] for x in a]),
              '/'.join('%.2f' % x[0] for x in c), '/'.join('%.2f' % x[0] for x in a)))
