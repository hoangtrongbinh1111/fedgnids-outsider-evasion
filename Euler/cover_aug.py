'''
Cover-aware training augmentation (2026-12-15). Training only; active when COVER_AUG>0.
For a random subset (prob COVER_AUG) of (snapshot, destination) nodes, add m synthetic "familiar"
message-passing edges (u', v): u' is drawn from the benign sources that contact v somewhere in the
training history (familiar pair), so that the injected edges hold a trust-mass fraction rho ~
U[0, COVER_RHO] of the aggregation mass at v. Injected edges carry weight COVER_EW (default 0.5, the
test-time inject_ew) and the training trust (1). They are message-passing only (never scored).
'''
import os
import torch

_CACHE = {}


def _familiar(data, device):
    key = id(data)
    if key not in _CACHE:
        n = data.num_nodes
        ei = torch.cat([e for e in data.eis if e.size(1)], 1)
        k = torch.unique(ei[0].long() * n + ei[1].long())
        src, dst = k // n, k % n
        order = torch.argsort(dst)
        src, dst = src[order], dst[order]
        deg = torch.bincount(dst, minlength=n)
        ptr = torch.zeros(n + 1, dtype=torch.long)
        ptr[1:] = torch.cumsum(deg, 0)
        _CACHE.clear()
        _CACHE[key] = (src.to(device), ptr.to(device), deg.to(device))
    return _CACHE[key]


def augment(data, ei, ew, tr, T, n):
    p = float(os.environ.get('COVER_AUG', '0'))
    rmax = float(os.environ.get('COVER_RHO', '0.5'))
    mcap = int(os.environ.get('COVER_MMAX', '40'))
    dev = ei.device
    src_f, ptr, deg = _familiar(data, dev)
    N = T * n
    mass = torch.zeros(N, device=dev).index_add_(0, ei[1], tr)
    node = torch.arange(N, device=dev)
    fdeg = deg[node % n]
    sel = (torch.rand(N, device=dev) < p) & (mass > 0) & (fdeg > 0)
    node = node[sel]
    if node.numel() == 0:
        return ei, ew, tr
    rho = torch.rand(node.numel(), device=dev) * rmax
    m = torch.ceil(rho * mass[node] / (1 - rho)).clamp(1, mcap).long()
    node = torch.repeat_interleave(node, m)
    v = node % n
    t = node // n
    idx = ptr[v] + (torch.rand(node.numel(), device=dev) * deg[v]).long()
    idx = torch.minimum(idx, ptr[v + 1] - 1)
    u = src_f[idx] + t * n
    add = torch.stack([u, node])
    ew_add = torch.full((add.size(1),), float(os.environ.get('COVER_EW', '0.5')), device=dev, dtype=ew.dtype)
    tr_add = torch.ones(add.size(1), device=dev, dtype=tr.dtype)
    return torch.cat([ei, add], 1), torch.cat([ew, ew_add]), torch.cat([tr, tr_add])
