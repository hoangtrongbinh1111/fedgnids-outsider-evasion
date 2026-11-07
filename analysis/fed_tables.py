"""LaTeX rows for the tables of the federation analysis (K = 4 subnet partition).

Table A (silo 3, seeds 0-2): missed malicious edges (SR, %) clean / b=1 / b=10, flagged covering edges at
b=10, clean AP and TPR at 0.1% and 1% FPR (clean / b=10), for
  federated model, white-box             F_sub_*/attack[_ptfrozen]_c3.json
  federated model, silo-local surrogate  F_sub_*/attack_transfer_L_sub{0,1,2,3}_*_c3.json
  silo 3 alone, white-box                L_sub3_*/attack[_ptfrozen]_c3.json
  silo 3 alone, other-silo surrogate     L_sub3_*/attack_transfer_L_sub{0,1,2}_*_c3.json
Table B: FPR (%) at each silo's cutoff, federated (seeds 0-4) vs own-silo model (seeds 0-2)."""
import json
import os

import numpy as np

ROOT = os.environ.get('RONA_EXPS', 'Exps/rona')
AGGS = [('gcn', '', 'ENTENTE-GCN'), ('gmedn', '_ptfrozen', r'\ours{}')]


def js(tag, name):
    f = os.path.join(ROOT, tag, name)
    return json.load(open(f)) if os.path.exists(f) else None


def tpr_at(f, fpr):
    if not os.path.exists(f):
        return None
    r = np.load(f)
    keep = ~r['inj'].astype(bool)
    p, y = r['p'][keep], r['y'][keep]
    return float((p[y] <= np.quantile(p[~y], fpr)).mean())


def fmt(v, pct=True, d=1):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return '--'
    return ('$%.' + str(d) + 'f$') % v if pct else ('$%.2f$' % v).replace('0.', '.')


def table_a():
    for agg, pt, name in AGGS:
        rows = []
        for model, attack in (('fed', None), ('fed', 'x'), ('loc', None), ('loc', 'x')):
            sr = {b: [] for b in ('clean', 'b1', 'b10')}
            flag, ap, t01, t1 = [], [], {'c': [], 'a': []}, {'c': [], 'a': []}
            per_seed = []
            for s in range(3):
                tgt = ('F_sub_%s_s%d' if model == 'fed' else 'L_sub3_%s_s%d') % (agg, s)
                if attack is None:
                    ds = [js(tgt, 'attack%s_c3.json' % pt)]
                else:
                    srcs = (0, 1, 2, 3) if model == 'fed' else (0, 1, 2)
                    ds = [js(tgt, 'attack_transfer_L_sub%d_%s_s%d%s_c3.json' % (k, agg, s, pt)) for k in srcs]
                ds = [d for d in ds if d]
                if not ds:
                    continue
                for b in sr:
                    if b == 'clean' and attack is not None:
                        continue
                    sr[b] += [100 * d[b]['SR'] for d in ds]
                flag += [100 * d['b10']['inj_flag_rate'] for d in ds]
                per_seed.append(np.mean([100 * d['b10']['SR'] for d in ds]))
                if attack is None:
                    ap.append(ds[0]['clean']['AP'])
                    rep = os.path.join(ROOT, tgt)
                    t01['c'].append(tpr_at(os.path.join(rep, 'replay_c3_clean.npz'), 0.001))
                    t01['a'].append(tpr_at(os.path.join(rep, 'replay_c3_plan_b10%s_c3.npz' % pt), 0.001))
                    t1['c'].append(tpr_at(os.path.join(rep, 'replay_c3_clean.npz'), 0.01))
                    t1['a'].append(tpr_at(os.path.join(rep, 'replay_c3_plan_b10%s_c3.npz' % pt), 0.01))
            m = lambda v: float(np.mean([x for x in v if x is not None])) if [x for x in v if x is not None] else None
            label = {('fed', None): 'Federated, white-box', ('fed', 'x'): 'Federated, surrogate (silos 0--3)',
                     ('loc', None): 'Silo 3 alone, white-box', ('loc', 'x'): 'Silo 3 alone, surrogate (silos 0--2)'}
            rows.append(' & '.join([label[(model, attack)], str(len(sr['b10'])),
                                    fmt(m(sr['clean'])), fmt(m(sr['b1'])), fmt(m(sr['b10'])),
                                    '/'.join('%.1f' % x for x in per_seed), fmt(m(flag), d=0),
                                    fmt(m(ap), False), fmt(m(t01['c']), False), fmt(m(t01['a']), False),
                                    fmt(m(t1['c']), False), fmt(m(t1['a']), False)]) + r' \\')
        print(r'\multicolumn{12}{@{}l}{\emph{%s}} \\' % name)
        print('\n'.join(rows))


def silo_fpr(tag, k):
    f = os.path.join(ROOT, tag, 'replay_c%d_clean.npz' % k)
    if os.path.exists(f):
        r = np.load(f)
        ben = ~r['y'] & ~r['inj'].astype(bool)
        return 100 * float((r['p'][ben] <= float(r['cutoff'])).mean())
    d = js(tag, 'clean.json')
    return 100 * d['FPR'] if d else None


def table_b():
    for agg, pt, name in AGGS:
        cells = []
        for k in range(4):
            fed = [silo_fpr('F_sub_%s_s%d' % (agg, s), k) for s in range(5)]
            loc = [silo_fpr('L_sub%d_%s_s%d' % (k, agg, s), k) for s in range(3)]
            cells.append('$%.1f$ ($%.1f$--$%.1f$) & $%.1f$ ($%.1f$--$%.1f$)' % (
                np.mean(fed), min(fed), max(fed), np.mean(loc), min(loc), max(loc)))
            pair = sum(l < f for f, l in zip(fed[:3], loc))
            cells[-1] += ' %% own-silo lower on %d/3 seeds' % pair
        print(name + ' & ' + ' & '.join(c.split(' %')[0] for c in cells) + r' \\')
        print('% ' + ' | '.join(c.split(' %')[1] if '%' in c else '' for c in cells))


if __name__ == '__main__':
    table_a()
    print()
    table_b()
