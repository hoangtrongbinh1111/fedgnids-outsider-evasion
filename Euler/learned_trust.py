"""
Monotone, history-conditioned, learnable trust function (replaces tau0 / kappa_cap).

    tau(u, v) = sigmoid( softplus(alpha(x)) * log1p(nu) / L + beta(x) ),   x = log-scaled endpoint history degrees

nu is the number of snapshots in which the directed pair was seen. Monotone non-decreasing in nu by
construction (softplus >= 0). Node statistics come from the silo's own history (train windows), never from labels.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LearnedTrust(nn.Module):
    def __init__(self, hidden=16, lmax=8.0):
        super().__init__()
        self.lmax = lmax
        self.alpha = nn.Sequential(nn.Linear(4, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.beta = nn.Sequential(nn.Linear(4, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        with torch.no_grad():                         # start close to 'trust grows with history'
            self.alpha[2].bias.fill_(0.5)
            self.beta[2].bias.fill_(-2.0)
        self.register_buffer('indeg', torch.zeros(1))
        self.register_buffer('outdeg', torch.zeros(1))
        self.ready = False

    def set_stats(self, n, counter):
        """Node statistics (log of total historical in / out count) from a Counter {u*n+v: count}."""
        ind, outd = np.zeros(n), np.zeros(n)
        for k, c in counter.items():
            u, v = divmod(int(k), n)
            outd[u] += c
            ind[v] += c
        scale = np.log1p(max(ind.max(), outd.max(), 1.0))
        self.indeg = torch.tensor(np.log1p(ind) / scale, dtype=torch.float)
        self.outdeg = torch.tensor(np.log1p(outd) / scale, dtype=torch.float)
        self.ready = True

    def forward(self, cnt, src, dst, n=None):
        dev = next(self.parameters()).device
        cnt = cnt.to(dev).float()
        src, dst = src.to(dev).long(), dst.to(dev).long()
        ind, outd = self.indeg.to(dev), self.outdeg.to(dev)
        x = torch.stack([outd[src], ind[src], outd[dst], ind[dst]], 1)
        a = F.softplus(self.alpha(x)).squeeze(1)
        b = self.beta(x).squeeze(1)
        return torch.sigmoid(a * torch.log1p(cnt) / self.lmax * 4.0 + b)

    def fn(self, cnt, src, dst, n):
        """Hook-facing call: node statistics are built lazily from the silo's train history."""
        if not self.ready:
            from loaders import rona_hooks as RH
            hist = RH.HISTORY.get('All', {}).get('train')
            if hist:
                self.set_stats(n, hist)
        if not self.ready:
            return torch.ones(len(cnt))
        return self.forward(cnt, src, dst, n)

    def save(self, path):
        sd = {k: v for k, v in self.state_dict().items() if k.startswith(('alpha', 'beta'))}
        torch.save({'sd': sd, 'lmax': self.lmax}, path)

    @classmethod
    def load(cls, path):  # noqa: D102
        d = torch.load(path, map_location='cpu')
        m = cls(lmax=d['lmax'])
        m.load_state_dict(d['sd'], strict=False)
        return m


def install(path):
    """Load a checkpoint and make the data loader use it instead of the hand-set temporal_trust."""
    from loaders import rona_hooks as RH
    m = LearnedTrust.load(path)
    m.eval()
    RH.TRUST_FN = m.fn
    return m
