"""
Destination-reliability (cold-start) trust, test time only.
n_v = number of distinct in-neighbours of v in the frozen attack-free history (train+val).
rel(v) = min(1, (n_v+1)/(n0+1))**gamma.
mode 'a': trust = temporal_trust * rel(v)                      (whole edge weight discounted)
mode 'b': trust = tau0 + (temporal_trust - tau0) * rel(v)      (trust growth above the unseen floor discounted)
Env: COLD_N0, COLD_GAMMA, COLD_MODE. COLD_CAUSAL=1 (2026-12-17, additive): the caller may set Cold.extra[t] (n-vector of
earlier-in-test-stream in-neighbour mass, see rona_causal_preest.py); unset = unchanged behaviour.
"""
import numpy as np
import torch
from models.robust_conv import temporal_trust


class Cold:
    def __init__(self, n0=5, gamma=1.0, mode='a'):
        self.n0, self.gamma, self.mode = n0, gamma, mode
        self.rel = None

    def _build(self, n):
        from loaders import rona_hooks as RH
        h = None
        for client in ('All', 'Fed'):
            c = RH.HISTORY.get(client)
            if c and c.get('train') and c.get('val'):
                h = c
                break
        if h is None:
            return False
        import os
        pairs = set(h['train']) | set(h['val'])
        indeg = np.zeros(n, dtype=np.float32)
        est = os.environ.get('COLD_EST', 'count')       # 'count' (default) | 'weighted' (dwell-weighted establishment)
        k0 = float(os.environ.get('COLD_K0', '9'))
        for k in pairs:
            u, v = divmod(int(k), n)
            if u != v:
                if est == 'weighted':
                    c = h['train'].get(k, 0) + h['val'].get(k, 0)
                    indeg[v] += min(1.0, c / k0)
                else:
                    indeg[v] += 1
        pm = int(os.environ.get('PREESTAB_N', '0'))      # oracle pre-establishment attack: m fake history in-neighbours
        if pm > 0:
            pc = float(os.environ.get('PREESTAB_CNT', '1'))   # history count credited to each fake in-neighbour
            add = (min(1.0, pc / k0) if est == 'weighted' else 1.0) * pm
            for v in [int(x) for x in os.environ.get('PREESTAB_DST', '810,813,805').split(',')]:
                indeg[v] += add
            print('PREESTAB: +%g n_v at victims (m=%d, cnt=%g, est=%s)' % (add, pm, pc, est), flush=True)
        self.indeg = indeg
        self.rel = torch.tensor(np.minimum(1.0, (indeg + 1.0) / (self.n0 + 1.0)) ** self.gamma)
        print('COLD built: n0=%g gamma=%g mode=%s; frac hosts n_v<n0: %.3f, rel quantiles %s' % (
            self.n0, self.gamma, self.mode, float((indeg < self.n0).mean()),
            np.quantile(self.rel.numpy(), [.1, .25, .5, .75]).tolist()), flush=True)
        return True

    def fn(self, cnt, src, dst, n):
        from loaders import rona_hooks as RH
        tau0 = RH.CFG['tau0']
        tr = temporal_trust(cnt.cpu(), tau0, RH.CFG['cap']).float()
        if self.rel is None and not self._build(n):
            return tr
        if getattr(self, 'extra', None) is not None and RH.CUR_PHASE == 'test':
            # causal variant (COLD_CAUSAL): in-degree also counts in-neighbours observed earlier in the test stream
            # (table self.extra[t] computed by the caller from the stream; weighted by min(1, buckets/k0))
            ind = torch.as_tensor(self.indeg) + torch.as_tensor(self.extra[RH.CUR_T])
            r = (torch.clamp((ind + 1.0) / (self.n0 + 1.0), max=1.0) ** self.gamma)[dst.long().cpu()]
        else:
            r = self.rel[dst.long().cpu()]
        return tr * r if self.mode == 'a' else tau0 + (tr - tau0) * r


def install(n0=5, gamma=1.0, mode='a'):
    from loaders import rona_hooks as RH
    m = Cold(n0, gamma, mode)
    RH.TRUST_FN = m.fn
    return m
