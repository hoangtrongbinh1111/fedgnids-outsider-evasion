'''
Review check (theory vs implementation): how far is the deployed K=3 smoothed IRLS location of
gmedn from the exact weighted geometric median, on clean and attacked OpTC windows?

For every gmedn aggregation call during a replay, the exact median is computed with 300 plain
Weiszfeld iterations (weights a_ij / max(d_ij, 1e-9)) from the same start, and per node
    r_i = ||mu_i^(K) - mu_i^*|| / rho_i^*,   rho_i^* = n-weighted mean distance of the messages to mu_i^*
is recorded (nodes with at least two distinct neighbours).  Prints quantiles per plan.

    python Euler/rona_irls_gap.py --tag F_entente_gmedn_s0 --plugin_trust frozen \
        --plans clean Exps/rona/F_entente_gmedn_s0/plan_b10_ptfrozen.pt
'''
import os
import runpy
import sys

import numpy as np
import torch
from torch_scatter import scatter_add

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import robust_conv as RC  # noqa: E402

STATS = []
_orig = RC.RobustConv._irls


def _irls(self, h, src, dst, a, n):
    out = _orig(self, h, src, dst, a, n)
    with torch.no_grad():
        mu = h
        for _ in range(300):
            d = (h[src] - mu[dst]).norm(dim=1).clamp(min=1e-9)
            w = a / d
            mu = self._wmean(h, src, dst, w, n)
        d = (h[src] - mu[dst]).norm(dim=1)
        rho = scatter_add(a * d, dst, dim=0, dim_size=n) / (scatter_add(a, dst, dim=0, dim_size=n) + 1e-12)
        cnt = scatter_add(torch.ones_like(a), dst, dim=0, dim_size=n)
        ok = (cnt >= 3) & (rho > 1e-6)          # self-loop + at least two neighbours
        r = ((out - mu).norm(dim=1) / rho.clamp(min=1e-12))[ok]
        STATS.append(r.detach().cpu().numpy())
    return out


RC.RobustConv._irls = _irls

import builtins  # noqa: E402

_print = builtins.print


def _p(*a, **k):
    if a and isinstance(a[0], str) and a[0].startswith('REPLAY'):
        r = np.concatenate(STATS) if STATS else np.zeros(1)
        _print('IRLSGAP', a[1].split('_')[-1] if len(a) > 1 else '', 'n=%d' % len(r),
               'median %.4f  p99 %.4f  p99.9 %.4f  max %.4f' % (
                   np.median(r), np.quantile(r, 0.99), np.quantile(r, 0.999), r.max()), flush=True)
        STATS.clear()
    _print(*a, **k)


builtins.print = _p
sys.argv = ['rona_replay.py'] + sys.argv[1:] + ['--prefix', 'irlsgap']
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rona_replay.py'), run_name='__main__')
