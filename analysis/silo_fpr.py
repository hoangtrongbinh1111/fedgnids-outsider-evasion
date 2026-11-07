"""Who pays the false alarms of the shared model?

Per silo of the K = 4 subnet partition, the FPR of the federated detector at that silo's own validation
cutoff (replay_c{k}_clean.npz of F_sub_{gcn,gmedn}_s*), overall and split into benign test edges whose
host pair was seen before the baseline freeze and never-seen ones. With --local, also the FPR of the
model trained on that silo alone (L_sub{k}_*/clean.json)."""
import json
import os

import numpy as np

ROOT = os.environ.get('RONA_EXPS', 'Exps/rona')


def silo_fpr(tag, k):
    f = os.path.join(ROOT, tag, 'replay_c%d_clean.npz' % k)
    if not os.path.exists(f):
        return None
    r = np.load(f)
    ben = ~r['y'] & ~r['inj'].astype(bool)
    fl = r['p'] <= float(r['cutoff'])
    seen = r['hist'] > 0
    return (100 * fl[ben].mean(), 100 * fl[ben & seen].mean(), 100 * fl[ben & ~seen].mean(), int(ben.sum()))


if __name__ == '__main__':
    for agg in ('gcn', 'gmedn'):
        print('\n== %s: FPR%% at the silo cutoff, overall / seen pairs / never-seen pairs (n benign)' % agg)
        for k in range(4):
            rows, loc = [], []
            for s in range(5):
                v = silo_fpr('F_sub_%s_s%d' % (agg, s), k)
                if v:
                    rows.append(v)
                lf = os.path.join(ROOT, 'L_sub%d_%s_s%d' % (k, agg, s), 'clean.json')
                if os.path.exists(lf):
                    loc.append(100 * json.load(open(lf))['FPR'])
            a = np.array(rows)
            fa = []
            for s in range(5):
                fa_s = []
                for j in range(4):
                    r = np.load(os.path.join(ROOT, 'F_sub_%s_s%d' % (agg, s), 'replay_c%d_clean.npz' % j))
                    ben = ~r['y'] & ~r['inj'].astype(bool)
                    fa_s.append(int((ben & (r['p'] <= float(r['cutoff']))).sum()))
                fa.append(fa_s[k] / sum(fa_s))
            print('  silo %d share of all false alarms of the shared model: %.1f-%.1f%% (mean %.1f)' % (
                k, 100 * min(fa), 100 * max(fa), 100 * np.mean(fa)))
            print('  silo %d (n=%d): fed overall %.1f-%.1f (mean %.1f) | seen %.1f-%.1f | never-seen %.1f-%.1f | '
                  'local overall %s' % (k, int(a[0, 3]), a[:, 0].min(), a[:, 0].max(), a[:, 0].mean(),
                                        a[:, 1].min(), a[:, 1].max(), a[:, 2].min(), a[:, 2].max(),
                                        ' '.join('%.1f' % x for x in loc) or '--'))
