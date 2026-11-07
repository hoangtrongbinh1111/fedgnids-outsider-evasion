"""Federated (shared model) vs local-only detectors on the K=4 subnet partition.

Silo 3 logs all malicious edges. For each detector and seed this prints, on silo 3's view:
  fed    the federated model (F_sub_*): clean and white-box attack (any member's leaked copy is the
         deployed model, so every leak is white-box)
  local  the model trained on silo 3 alone (L_sub3_*): clean and white-box attack (leak of silo 3)
  xfer   plans crafted on another silo's local model (L_sub{0,1,2}_*) and replayed on L_sub3_*
and, per silo, the clean FPR at the cutoff of the federated vs the local model.
SR = missed malicious edges, FPR at the validation cutoff, AP, flag = flagged covering edges."""
import json
import os

import numpy as np

ROOT = os.environ.get('RONA_EXPS', 'Exps/rona')
AGGS = {'gcn': '', 'gmedn': '_ptfrozen'}


def js(tag, name):
    f = os.path.join(ROOT, tag, name)
    return json.load(open(f)) if os.path.exists(f) else None


def fpr_silo(tag, k):
    f = os.path.join(ROOT, tag, 'replay_c%d_clean.npz' % k)
    if not os.path.exists(f):
        return None
    r = np.load(f)
    ben = ~r['y'] & ~r['inj'].astype(bool)
    return float((r['p'][ben] <= float(r['cutoff'])).mean())


def row(d, b):
    if d is None or b not in d:
        return '   --  '
    x = d[b]
    return '%5.1f/%4.1f/%.2f' % (100 * x['SR'], 100 * x['FPR'], x['AP']) + \
        ('/%3.0f' % (100 * x['inj_flag_rate']) if b != 'clean' else '    ')


if __name__ == '__main__':
    print('SR/FPR/AP[/flag] on silo 3 view, b = clean, 1, 10')
    for agg, pt in AGGS.items():
        agg_rows = {}
        for s in range(3):
            fed = js('F_sub_%s_s%d' % (agg, s), 'attack%s_c3.json' % pt)
            loc = js('L_sub3_%s_s%d' % (agg, s), 'attack%s_c3.json' % pt)
            print('\n== %s seed %d' % (agg, s))
            for name, d in (('fed', fed), ('local', loc)):
                print('  %-12s' % name, '  '.join(row(d, b) for b in ('clean', 'b1', 'b10')))
                if d:
                    agg_rows.setdefault(name, []).append([d[b]['SR'] for b in ('clean', 'b1', 'b10')])
            for k in (0, 1, 2):
                src = 'L_sub%d_%s_s%d' % (k, agg, s)
                d = js('L_sub3_%s_s%d' % (agg, s), 'attack_transfer_%s%s_c3.json' % (src, pt))
                print('  %-12s' % ('xfer silo%d' % k), '  '.join(row(d, b) for b in ('b1', 'b10')))
                if d:
                    agg_rows.setdefault('xfer', []).append([d[b]['SR'] for b in ('b1', 'b10')])
            fr = []
            for k in range(4):
                lf = js('L_sub%d_%s_s%d' % (k, agg, s), 'clean.json')
                fr.append('silo%d fed %s local %s' % (
                    k, '%.1f' % (100 * fpr_silo('F_sub_%s_s%d' % (agg, s), k)) if fpr_silo('F_sub_%s_s%d' % (agg, s), k) is not None else '--',
                    '%.1f' % (100 * lf['FPR']) if lf else '--'))
            print('  clean FPR%  ' + ' | '.join(fr))
        print('\n## %s means over available seeds' % agg)
        for name, v in agg_rows.items():
            print('  %-6s n=%d SR%%' % (name, len(v)), np.round(100 * np.mean(v, axis=0), 1))
