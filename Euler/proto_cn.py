"""
Offline discriminability test (2026-12-10): can a structural prior separate covering edges from benign edges?
Features computed from the train+val history graph only (no model, no labels, no attack knowledge):
  count  nu(u,v)         : snapshots the directed pair was seen (current trust signal)
  cn     |N(u) & N(v)|   : common neighbours (undirected)
  aa     sum 1/log(deg)  : Adamic-Adar over common neighbours
  jac    Jaccard(N(u),N(v))
Covers = injected pairs of a saved plan. Benign = test edges that are not malicious and not injected.
AUC > 0.5 means 'covers have LOWER feature value than benign edges'.
"""
import argparse
import os
import sys
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rona_run as R
from rona_attack import load_model
from loaders import rona_hooks as RH


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--plans', nargs='+', required=True)
    ap.add_argument('--cpu', type=int, default=1)
    c = ap.parse_args()
    R.set_seed(0)
    dev = torch.device('cpu') if c.cpu else torch.device('cuda')
    a, s, times, loader, model, h0 = load_model(c.tag, dev)
    hist = RH.HISTORY['All']
    cnt = hist['train'] + hist['val']
    # recover n from a test pass
    _, raw = R.evaluate(model, h0, times, s, loader, dev, return_raw=True)
    n = model.gcns.module.data.num_nodes
    adj = defaultdict(set)
    for k in cnt:
        u, v = divmod(k, n)
        adj[u].add(v)
        adj[v].add(u)
    deg = {u: len(vs) for u, vs in adj.items()}

    def feats(u, v):
        cn = adj[u] & adj[v]
        aa = sum(1.0 / np.log(max(deg[w], 2)) for w in cn)
        un = len(adj[u] | adj[v])
        return [cnt.get(u * n + v, 0), len(cn), aa, len(cn) / un if un else 0.0]

    data = model.gcns.module.data
    ben = []
    for t in range(data.T):
        ei, y = data.eis[t], (data.ys[t] > 0).numpy()
        for j in np.where(~y)[0][:200]:      # subsample benign edges per window
            ben.append(feats(int(ei[0, j]), int(ei[1, j])))
    ben = np.array(ben)
    print('benign test edges sampled', len(ben), ' share with cn>0: %.3f' % (ben[:, 1] > 0).mean(),
          ' share with count>=3: %.3f' % (ben[:, 0] >= 3).mean())
    names = ['count', 'cn', 'aa', 'jaccard']
    tagdir = os.path.join(R.OUT_ROOT, c.tag)
    for pn in c.plans:
        plan = torch.load(os.path.join(tagdir, pn), map_location='cpu')
        cov = np.array([feats(int(u), int(v)) for t, e in plan.items() for u, v in np.asarray(e).T])
        print('\n%s: %d covering edges, %d distinct pairs' % (pn, len(cov), len({(int(u), int(v)) for e in plan.values() for u, v in np.asarray(e).T})))
        print('  covers: share cn>0 %.3f, share count>=3 %.3f' % ((cov[:, 1] > 0).mean(), (cov[:, 0] >= 3).mean()))
        for i, nm in enumerate(names):
            x = np.r_[cov[:, i], ben[:, i]]
            yy = np.r_[np.ones(len(cov)), np.zeros(len(ben))]
            print('  %-8s median covers %.3f vs benign %.3f | AUC(cover lower) %.3f' % (
                nm, np.median(cov[:, i]), np.median(ben[:, i]), roc_auc_score(yy, -x)))
        # among benign edges that are FAMILIAR (count>=3), does cn still separate?
        fam = ben[ben[:, 0] >= 3]
        x = np.r_[cov[:, 1], fam[:, 1]]
        yy = np.r_[np.ones(len(cov)), np.zeros(len(fam))]
        print('  vs familiar benign only (count>=3, n=%d): cn AUC %.3f, share cn>0 benign %.3f'
              % (len(fam), roc_auc_score(yy, -x), (fam[:, 1] > 0).mean()))


if __name__ == '__main__':
    main()
