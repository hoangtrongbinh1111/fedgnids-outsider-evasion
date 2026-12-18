'''
Plans for a malicious client (insider) that backdoors the federated detector through its own
training data. In the same training snapshots as the outsider pre-positioning plan
(--like, default Exps/plans/prepos_k30.pt) the insider adds every unique malicious (src, dst)
pair of the test period plus trigger edges from each malicious source to `--n_trigger` hosts of
its own silo. The training plan is used with rona_run.py --train_inject <plan> --inject_client k,
so only client k trains on these edges.

The test plan adds the same trigger edges (each malicious source of a window -> the trigger
hosts) in every test window with malicious edges, i.e. the outsider half of a combined attack.

    python Euler/rona_make_insider.py --client 0 --out_train Exps/plans/insider_c0_train.pt \
        --out_test Exps/plans/insider_c0_trigger.pt
'''
import argparse
import glob
import os
import sys
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loaders import rona_hooks as RH  # noqa: E402,F401  (TData unpickling needs the loaders package)
import rona_run as R  # noqa: E402


def largest(pattern):
    return torch.load(sorted(glob.glob(pattern), key=os.path.getsize)[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--client', type=int, default=0)
    ap.add_argument('--n_trigger', type=int, default=2)
    ap.add_argument('--like', default='Exps/plans/prepos_k30.pt')
    ap.add_argument('--cluster_fname', default='optc_2_2.json')
    ap.add_argument('--out_train', required=True)
    ap.add_argument('--out_test', default=None)
    ap.add_argument('--cover_from', default=None,
                    help='attack plan {snapshot: 2 x m}; its covering edges replace the trigger edges, '
                         'so the insider teaches the model that the attack pattern is normal')
    a = ap.parse_args()
    mc = R.load_machine_clusters('./data/fl_lanl/ip_dict.json', R.AUX + a.cluster_fname, 'OPTC')
    test = largest(os.path.join(RH.CACHE_DIR, 'test_*.pt'))   # client 'All' is the largest
    train = largest(os.path.join(RH.CACHE_DIR, 'train_*.pt'))
    pairs = sorted({(s, d) for t in range(test.T)
                    for s, d in zip(*test.eis[t][:, test.ys[t] > 0].tolist())})
    # trigger hosts: the most active hosts of the insider's silo in the training period
    deg = Counter()
    for t in range(train.T):
        ei = train.eis[t]
        deg.update(ei[0].tolist())
        deg.update(ei[1].tolist())
    own = [h for h, _ in deg.most_common() if mc.get(int(h)) == a.client]
    trig = own[:a.n_trigger]
    srcs = sorted({s for s, _ in pairs})
    if a.cover_from:
        cov = torch.load(a.cover_from)
        cover = sorted({(int(x), int(y)) for v in cov.values() for x, y in np.asarray(v).T.tolist()})
        tr_edges = np.array(pairs + cover).T
        print('covering edges of the surrogate plan: %d' % len(cover))
    else:
        tr_edges = np.array(pairs + [(s, h) for s in srcs for h in trig]).T
    snaps = sorted(torch.load(a.like).keys())
    plan = {int(t): tr_edges.copy() for t in snaps}
    test_plan = {}
    for t in range(test.T):
        m = test.ys[t] > 0
        if m.any():
            ss = sorted(set(test.eis[t][0, m].tolist()))
            test_plan[t] = np.array([(s, h) for s in ss for h in trig]).T
    os.makedirs(os.path.dirname(a.out_train), exist_ok=True)
    torch.save(plan, a.out_train)
    if a.out_test:
        os.makedirs(os.path.dirname(a.out_test), exist_ok=True)
        torch.save(test_plan, a.out_test)
    print('insider client %d, trigger hosts %s (silo %s), %d pairs, %d sources, %d training edges in %d '
          'snapshots, trigger plan: %d windows, %d edges'
          % (a.client, trig, [mc.get(int(h)) for h in trig], len(pairs), len(srcs), tr_edges.shape[1],
             len(snaps), len(test_plan), sum(v.shape[1] for v in test_plan.values())))


if __name__ == '__main__':
    main()
