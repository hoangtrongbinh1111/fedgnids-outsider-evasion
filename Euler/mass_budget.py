"""
Per-node trust-mass budget (test time only, no retraining).
For node v and window, the trust mass of incoming 'low-count' edges (history count < c0) is capped at
B_v = max(q-quantile of v's per-window low-count mass over the benign validation windows, floor).
mode 'low': cap only the low-count mass.  mode 'all': cap total incoming mass B_v (quantile of total mass) by
shrinking only the low-count edges (never below fmin).
Statistics are recorded while the val phase is attached (history['train'] filled, history['val'] empty).
"""
import torch
from models.robust_conv import temporal_trust


class MassBudget:
    def __init__(self, mode='low', q=0.9, c0=12, floor=0.3, fmin=0.05):
        self.mode, self.q, self.c0, self.floor, self.fmin = mode, q, c0, floor, fmin
        self.rec = []
        self.B = None
        self.nclip = 0
        self.nwin = 0

    def _phase(self):
        return getattr(self, 'ph', 'train')

    def _mass(self, tr, cnt, dst, n):
        low = (cnt < self.c0)
        ml = torch.zeros(n).index_add_(0, dst.long(), tr * low.float())
        mt = torch.zeros(n).index_add_(0, dst.long(), tr)
        return low, ml, mt

    def fn(self, cnt, src, dst, n):
        from loaders import rona_hooks as RH
        cnt = cnt.cpu(); dst = dst.cpu()
        tr = temporal_trust(cnt, RH.CFG['tau0'], RH.CFG['cap']).float()
        ph = self._phase()
        low, ml, mt = self._mass(tr, cnt, dst, n)
        m = ml if self.mode == 'low' else mt
        if ph == 'val':
            self.rec.append(m.clone())
            return tr
        if ph == 'train':
            return tr
        if self.B is None:
            if not self.rec:
                print('MB: no val stats, pass-through', flush=True); return tr
            S = torch.stack(self.rec)                       # (W, n)
            S = torch.where(S > 0, S, torch.full_like(S, float('nan')))
            B = torch.nanquantile(S, self.q, dim=0)
            B = torch.where(torch.isnan(B), torch.zeros_like(B), B)
            self.B = torch.clamp(B, min=self.floor)
            print('MB built: W=%d mode=%s q=%.2f c0=%d floor=%.2f  B quantiles %s' % (
                S.size(0), self.mode, self.q, self.c0, self.floor,
                torch.quantile(self.B, torch.tensor([.1, .5, .9, .99])).tolist()), flush=True)
        B = self.B
        if self.mode == 'low':
            f = torch.clamp(B / ml.clamp(min=1e-9), max=1.0)
        else:
            rest = mt - ml
            f = torch.clamp((B - rest) / ml.clamp(min=1e-9), min=self.fmin, max=1.0)
            f = torch.where(mt > B, f, torch.ones_like(f))
        fe = torch.where(low, f[dst.long()], torch.ones(len(tr)))
        self.nwin += 1
        self.nclip += int((fe < 0.999).sum())
        if self.nwin % 50 == 0:
            print('MB test windows %d, clipped edges so far %d' % (self.nwin, self.nclip), flush=True)
        return tr * fe


def install(**kw):
    from loaders import rona_hooks as RH
    m = MassBudget(**kw)
    RH.TRUST_FN = m.fn
    orig = RH._attach_trust

    def wrapped(data, phase, client):
        m.ph = phase
        if phase == 'val':
            m.rec = []
        return orig(data, phase, client)
    RH._attach_trust = wrapped
    return m
