"""
Behavioural-consistency trust (BCT) - test-time only, no retraining, no labels.

    trust(u, v) = temporal_trust(count(u, v)) * beta(u, v) ** lam

temporal_trust is the (probation or window) history trust of the host pair. beta is a behavioural factor
computed from the silo's own attack-free history graph (train + val): the number of common neighbours
CN(u, v) of the two hosts. A connection between hosts that never share a contact is structurally unlike
anything the silo has logged, even when the pair itself has been farmed into the history count.
beta is the empirical CDF of CN over the silo's benign history pairs, so it is calibrated by the data and
has no threshold; lam is the only knob (lam = 0 recovers the plain history trust).

Optional defender-side randomisation (rand > 0): every call multiplies the trust of an edge by a factor
drawn from U(1 - rand, 1) with a secret seed that the attacker does not see.
"""
import numpy as np
import torch

from models.robust_conv import temporal_trust


class BCT:
    def __init__(self, lam=0.5, floor=0.05, rand=0.0, seed=12345, lamt=0.0):
        self.lam, self.floor, self.rand, self.lamt = lam, floor, rand, lamt
        self.tcdf = None
        self.gen = torch.Generator().manual_seed(seed)
        self.cn = None
        self.cdf = None
        self.key = None

    def _build(self, n):
        from loaders import rona_hooks as RH
        hist = None
        for client in ('All', 'Fed'):
            h = RH.HISTORY.get(client)
            if h and h.get('train') and h.get('val') is not None:
                hist = h
                break
        if hist is None:
            print('BCT: no history yet, keys', list(RH.HISTORY.keys()), flush=True)
            return False
        pairs = set(hist['train']) | set(hist['val'])
        o = np.zeros((n, n), dtype=np.float32)           # o[u, v] = 1 if u contacted v in the benign history
        for k in pairs:
            u, v = divmod(int(k), n)
            if u != v:
                o[u, v] = 1.0
        nrm = np.linalg.norm(o, axis=1, keepdims=True)
        on = o / np.maximum(nrm, 1e-9)
        sim = on @ on.T                                  # cosine similarity of the destination sets of two hosts
        np.fill_diagonal(sim, 0.0)
        # behavioural plausibility of u -> v: mean similarity of u to the hosts that already contact v
        cn = (sim @ o) / (o.sum(0, keepdims=True) + 1.0)
        idx = np.array([divmod(int(k), n) for k in pairs])
        vals = np.sort(cn[idx[:, 0], idx[:, 1]])
        self.cn = torch.tensor(cn)
        self.cdf = torch.tensor(vals)
        self.pairs_idx = idx
        print('BCT built: pairs %d, score quantiles %s' % (len(pairs), np.quantile(vals, [.1,.25,.5,.75,.9]).tolist()), flush=True)
        return True

    def _build_tod(self, n, pairs_idx):
        from loaders import rona_hooks as RH
        tod = None
        for client in ('All', 'Fed'):
            if client in RH.TOD and RH.TOD[client]['wins'].sum() > 0:
                tod = RH.TOD[client]
                break
        if tod is None:
            return False
        self.tod = tod
        a = self._tod_score(pairs_idx[:, 0], pairs_idx[:, 1], None)       # all 24 hours of every benign pair
        self.tcdf = torch.tensor(np.sort(a.flatten()))
        print('BCT tod built: score quantiles %s' % np.quantile(a, [.1, .25, .5, .75, .9]).tolist(), flush=True)
        return True

    def _tod_score(self, src, dst, hr):
        t = self.tod
        w = t['wins'][None, :] + 2.0
        out = (t['out'][np.asarray(src)] + 1.0) / w
        inn = (t['inn'][np.asarray(dst)] + 1.0) / w
        sc = np.sqrt(out * inn)                                  # (m, 24)
        return sc if hr is None else sc[:, hr]

    def beta(self, src, dst, n):
        if self.cn is None and not self._build(n):
            return torch.ones(len(src))
        x = self.cn[src.long().cpu(), dst.long().cpu()]
        f = torch.searchsorted(self.cdf, x, right=True).float() / len(self.cdf)
        if not getattr(self, '_p', 0):
            self._p = 1
            print('BCT beta sample: n=%d mean=%.3f min=%.3f' % (len(f), f.mean(), f.min()), flush=True)
        return f.clamp(min=self.floor, max=1.0)

    def fn(self, cnt, src, dst, n):
        from loaders import rona_hooks as RH
        tr = temporal_trust(cnt.cpu(), RH.CFG['tau0'], RH.CFG['cap']).float()
        if self.lam > 0:
            tr = tr * self.beta(src, dst, n) ** self.lam
        if self.lamt > 0:
            if self.cn is None and not self._build(n):
                pass
            elif self.tcdf is None and not self._build_tod(n, self.pairs_idx):
                pass
            else:
                x = torch.tensor(self._tod_score(src.long().cpu().numpy(), dst.long().cpu().numpy(), RH.CUR_HR))
                f = torch.searchsorted(self.tcdf, x, right=True).float() / len(self.tcdf)
                tr = tr * f.clamp(min=self.floor, max=1.0) ** self.lamt
        if self.rand > 0:
            u = 1.0 - self.rand * torch.rand(len(tr), generator=self.gen)
            tr = tr * u
        return tr


def install(lam=0.5, rand=0.0, seed=12345, lamt=0.0):
    from loaders import rona_hooks as RH
    m = BCT(lam=lam, rand=rand, seed=seed, lamt=lamt)
    RH.TRUST_FN = m.fn
    return m
