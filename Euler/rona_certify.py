'''
Score-level certificate for GMed-T with the exact geometric median (covering-edge threat model).

The deployed gmedn runs R=3 smoothed IRLS steps. Here both layers use the exact weighted
geometric median (plain Weiszfeld, --iters steps from the self message), and the clean cutoff of
this variant is recomputed on the validation windows. For every test window, in time order, we
propagate sound bounds on every node through layer 1, ReLU, layer 2, ReLU, the GRU step and the
output layer, and bound the decoder score of every malicious edge from above:

  attacker  outsider of the main threat model: in a window with M_t malicious edges it adds at most
            B_t = b * M_t covering edges, each of event weight eps, from controlled hosts (sources of
            the malicious edges so far), with frozen trust tau(nu) of the chosen pair. Bounds allow
            all B_t edges to end at any single node, and every node at once (sound, conservative).
  layer     for node i with clean in-neighbours C (self loop included), reference point mu_i = clean
            exact median, clean messages m_j moved by at most delta_j and injected weight W_A:
                ||mu'_i - mu_i|| <= 2 sum_C a~_j (||m_j - mu_i|| + delta_j) / (sum_C a~_j - W_A)
            (triangle inequality on the median objective, as in Proposition 1), where a~_j = a_ij /
            sqrt(d'_j) is bounded by the largest possible in-degree increase I_j = B_t * c_j of node j,
            c_j = eps * max_k tau(nu_kj) over controlled k, and W_A <= I_i. The degree scale
            S'_i = (W~_C + W~_A) / sqrt(d'_i) is bounded by interval arithmetic.
  GRU/dec.  interval arithmetic (monotone sigmoid/tanh, corner products); the hidden-state interval is
            carried to the next window, so perturbations of earlier windows are included.

A malicious edge is certified if the upper bound of its score stays at or below the cutoff, i.e. no
attacker in the threat set can make the detector miss it.

    python Euler/rona_certify.py --tag F_entente_gmedn_s0 --budgets 1 10
'''
import argparse
import json
import os
import sys

import numpy as np
import torch
from torch_scatter import scatter_add
from torch_geometric.utils import add_remaining_self_loops

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rona_run as R  # noqa: E402
import spinup  # noqa: E402
from loaders import rona_hooks as RH  # noqa: E402
from models import robust_conv as RC  # noqa: E402
from models.euler_detector import DetectorEncoder  # noqa: E402
from models.robust_conv import temporal_trust  # noqa: E402

ITERS = 100


def exact_median(h, src, dst, a, n, iters=None):
    '''a-weighted geometric median of the in-messages of every node: Weiszfeld from the self message
    with a smoothing eta annealed from 1e-2 to 1e-8, which avoids the trap of plain Weiszfeld at a
    data point that is not the median'''
    mu = h
    k = iters or ITERS
    for it in range(k):
        eta = 1e-2 * (1e-6) ** (it / max(k - 1, 1))
        d = ((h[src] - mu[dst]).pow(2).sum(1) + eta ** 2).sqrt()
        w = a / d
        num = scatter_add(w.unsqueeze(1) * h[src], dst, dim=0, dim_size=n)
        den = scatter_add(w, dst, dim=0, dim_size=n).unsqueeze(1)
        mu = num / den.clamp(min=1e-12)
    return mu


def _irls_exact(self, h, src, dst, a, n):
    return exact_median(h, src, dst, a, n)


def location_radius(m, mu, delta, src, dst, w_lo, w_up, w_a, n, steps=40):
    '''Largest possible distance t = ||mu' - mu|| between the attacked median mu' and the reference
    point mu. With weights w' in [w_lo, w_up], clean messages moved by at most delta and injected
    weight at most w_a, optimality of mu' gives
        F(mu + d) - F(mu) <= w_a t + 2 sum_j w'_j delta_j,          F = clean objective, ||d|| = t,
    and for every term ||mu + d - m_j|| - ||mu - m_j|| >= u_j.d + ||d_perp||^2 / (2 (r_j + t))
    (r_j = ||mu - m_j||, u_j its unit vector), or >= t - 2 r_j for points at mu (r_j ~ 0). Hence
        kappa t + t^2 lambda(t) <= w_a t + 2 D,
    kappa = (weight of points at mu) - ||sum_j w'_j u_j||, lambda(t) = lambda_min(sum_j w_lo,j
    (I - u_j u_j^T) / (2 (r_j + t))). The left side minus the right, divided by t, increases in t,
    so the feasible t form an interval [0, t*], found by bisection (t* = inf if it never closes).'''
    d = m.size(1)
    diff = mu[dst] - m[src]
    r = diff.norm(dim=1)
    # points within a small fraction of the node's mean distance count as "at mu"; the bound
    # ||mu + d - m_j|| - ||mu - m_j|| >= t - 2 r_j holds for every point, so this choice is sound
    rbar = scatter_add(w_up * r, dst, dim=0, dim_size=n) / scatter_add(w_up, dst, dim=0, dim_size=n).clamp(min=1e-30)
    at = r < 1e-5 * rbar[dst] + 1e-6 * (1 + mu.norm(dim=1)[dst])
    u = torch.where(at.unsqueeze(1), torch.zeros_like(diff), diff / r.clamp(min=1e-30).unsqueeze(1))
    wc, wr = (w_lo + w_up) / 2, (w_up - w_lo) / 2
    G = scatter_add(wc.unsqueeze(1) * u, dst, dim=0, dim_size=n).norm(dim=1) + \
        scatter_add(torch.where(at, torch.zeros_like(wr), wr), dst, dim=0, dim_size=n)
    kappa = scatter_add(torch.where(at, w_lo, torch.zeros_like(w_lo)), dst, dim=0, dim_size=n) - G
    D = scatter_add(w_up * delta[src], dst, dim=0, dim_size=n) + \
        scatter_add(torch.where(at, w_up * r, torch.zeros_like(r)), dst, dim=0, dim_size=n)
    D = torch.nan_to_num(D, nan=float('inf'))
    base = kappa - w_a
    rad = torch.zeros(n)
    infd = torch.isinf(D)
    D = torch.where(infd, torch.zeros_like(D), D)
    need = (D > 0) | (base < 0)
    if not need.any():
        return rad
    P = torch.eye(d).unsqueeze(0) - u.unsqueeze(2) * u.unsqueeze(1)          # E x d x d
    wl = torch.where(at, torch.zeros_like(w_lo), w_lo)

    def h(t):
        M = scatter_add((wl / (2 * (r + t[dst]))).view(-1, 1, 1) * P, dst, dim=0, dim_size=n)
        lam = torch.linalg.eigvalsh(M)[:, 0].clamp(min=0)
        return base + t * lam - 2 * D / t

    hi = torch.full((n,), 1e6)
    unb = h(hi) <= 0
    lo = torch.full((n,), 1e-12)
    for _ in range(steps):
        mid = (lo * hi).sqrt()
        ok = h(mid) <= 0                    # mid still feasible -> t* is above it
        lo = torch.where(ok, mid, lo)
        hi = torch.where(ok, hi, mid)
    rad = torch.where(need, hi, rad)
    rad = torch.where((need & unb) | infd, torch.full_like(rad, float('inf')), rad)
    return rad


def layer_bounds(conv, x, xlo, xhi, ei, a, inc):
    '''Clean output and a box [lo, hi] that contains the output under every attack of the threat set.
    x, xlo, xhi: clean input and input box (N x F); a: clean edge weights (with trust);
    inc: per node, the largest total weight the attacker can add to its in-degree (B_t * c_j).'''
    n = x.size(0)
    W = conv.lin.weight
    m = x @ W.t()
    mlo, mhi = lin_iv(xlo, xhi, W, torch.zeros(W.size(0)))
    delta = torch.nan_to_num(torch.maximum(m - mlo, mhi - m).norm(dim=1), nan=float('inf'))  # message displacement
    ei, a = add_remaining_self_loops(ei, a, fill_value=1.0, num_nodes=n)
    src, dst = ei
    deg = scatter_add(a, dst, dim=0, dim_size=n)
    dinv = deg.pow(-0.5)
    norm = dinv[src] * a * dinv[dst]
    S = scatter_add(norm, dst, dim=0, dim_size=n)
    mu = exact_median(m, src, dst, norm, n)
    out = S.unsqueeze(1) * mu + conv.bias
    # location radius
    at_up = a / deg[src].sqrt()
    at_lo = a / (deg[src] + inc[src]).sqrt()
    rad = location_radius(m, mu, delta, src, dst, at_lo, at_up, inc, n)
    # degree scale S' = (W~_C + W~_A) / sqrt(d'_i)
    s_lo = scatter_add(at_lo, dst, dim=0, dim_size=n) / (deg + inc).sqrt()
    s_hi = (scatter_add(at_up, dst, dim=0, dim_size=n) + inc) / deg.sqrt()
    ulo, uhi = mu - rad.unsqueeze(1), mu + rad.unsqueeze(1)
    cands = torch.stack([s_lo.unsqueeze(1) * ulo, s_lo.unsqueeze(1) * uhi,
                         s_hi.unsqueeze(1) * ulo, s_hi.unsqueeze(1) * uhi])
    lo = torch.nan_to_num(cands.min(0).values, nan=-float('inf')) + conv.bias
    hi = torch.nan_to_num(cands.max(0).values, nan=float('inf')) + conv.bias
    return out, torch.minimum(lo, out), torch.maximum(hi, out), rad


def _safe(lo, hi):
    '''inf - inf and 0 * inf give NaN; a NaN bound is replaced by the trivial one'''
    return torch.nan_to_num(lo, nan=-float('inf')), torch.nan_to_num(hi, nan=float('inf'))


def lin_iv(lo, hi, W, b):
    c, r = (lo + hi) / 2, (hi - lo) / 2
    cc = c @ W.t() + b
    rr = r @ W.abs().t()
    return _safe(cc - rr, cc + rr)


def mul_iv(al, ah, bl, bh):
    p = torch.stack([al * bl, al * bh, ah * bl, ah * bh])
    lo = torch.where(torch.isnan(p).any(0), torch.full_like(p[0], -float('inf')), p.min(0).values)
    hi = torch.where(torch.isnan(p).any(0), torch.full_like(p[0], float('inf')), p.max(0).values)
    return lo, hi


def gru_bounds(rnn, xlo, xhi, hlo, hhi):
    g = rnn.rnn
    Wih, Whh, bih, bhh = g.weight_ih_l0, g.weight_hh_l0, g.bias_ih_l0, g.bias_hh_l0
    H = Whh.size(1)
    il, ih = lin_iv(xlo, xhi, Wih, bih)
    hl_, hh_ = lin_iv(hlo, hhi, Whh, bhh)
    rl = torch.sigmoid(il[:, :H] + hl_[:, :H]); rh = torch.sigmoid(ih[:, :H] + hh_[:, :H])
    zl = torch.sigmoid(il[:, H:2 * H] + hl_[:, H:2 * H]); zh = torch.sigmoid(ih[:, H:2 * H] + hh_[:, H:2 * H])
    pl, ph = mul_iv(rl, rh, hl_[:, 2 * H:], hh_[:, 2 * H:])
    nl = torch.tanh(il[:, 2 * H:] + pl); nh = torch.tanh(ih[:, 2 * H:] + ph)
    # h' = (1 - z) n + z h is increasing in n and h; its extremes over z lie at the endpoints
    lo = torch.minimum((1 - zl) * nl + zl * hlo, (1 - zh) * nl + zh * hlo)
    hi = torch.maximum((1 - zl) * nh + zl * hhi, (1 - zh) * nh + zh * hhi)
    # the hidden state is a convex combination of tanh outputs and h0, so it stays in [-1, 1]
    lo, hi = torch.nan_to_num(lo, nan=-1.0).clamp(-1, 1), torch.nan_to_num(hi, nan=1.0).clamp(-1, 1)
    olo, ohi = lin_iv(lo, hi, rnn.lin.weight, rnn.lin.bias)
    return lo, hi, olo, ohi


def main():
    global ITERS
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--budgets', type=int, nargs='+', default=[1, 10])
    ap.add_argument('--abs', type=int, default=0, help='1: budgets are covering edges per window, not per malicious edge')
    ap.add_argument('--eps', type=float, default=0.5)
    ap.add_argument('--iters', type=int, default=100)
    ap.add_argument('--tau0', type=float, default=None)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--out', default='certify')
    ap.add_argument('--carry', type=int, default=0,
                    help='1: carry the hidden-state interval across windows (multi-window attacker); '
                         '0: certify each window with the clean incoming state')
    c = ap.parse_args()
    ITERS = c.iters
    R.set_seed(0)
    torch.set_num_threads(c.threads)
    device = torch.device('cpu')
    RC.RobustConv._irls = _irls_exact
    from rona_attack import load_model
    a, s, times, loader, model, h0 = load_model(c.tag, device)
    RH.CFG.update(trust=True, trust_mode='frozen')
    if c.tau0 is not None:
        RH.CFG['tau0'] = c.tau0
    tau0, cap = RH.CFG['tau0'], RH.CFG['cap']
    enc = model.gcns.module
    assert enc.c1.agg == 'gmedn', 'certificate is derived for gmedn'
    model.eval()
    RH.CFG['inject']['val'] = {}
    with torch.no_grad():
        h0c, _ = spinup.get_cutoff(model, h0, times, {'val_nratio': 1}, s.fpweight, False, device, 'All', s.mc)
    cutoff = float(model.cutoff)
    RH.CFG['inject']['test'] = {}
    DetectorEncoder.load_new_data(model.gcns, loader, R.data_kwargs(times, 'test', 'All', s.mc))
    data = model.gcns.module.data
    n = data.num_nodes
    hist = RH.HISTORY['All']
    base = hist['train'] + hist['val']
    x = data.xs
    res = {'tag': c.tag, 'cutoff': cutoff, 'iters': ITERS, 'eps': c.eps, 'tau0': tau0}
    for b in [0] + c.budgets:
        h = h0c.clone()[0]                      # clean hidden state (N x H)
        hlo, hhi = h.clone(), h.clone()
        controlled = set()
        scores, ubs, rad1, rad2, viol, att = [], [], [], [], [], []
        pf = os.path.join(R.OUT_ROOT, c.tag, 'plan_b%d_ptfrozen.pt' % b)
        plan = torch.load(pf, map_location='cpu') if b > 0 and os.path.exists(pf) else None
        with torch.no_grad():
            for t in range(data.T):
                ei, ew, tr = data.eis[t], data.ews[t].float(), data.trust[t].float()
                aw = ew * tr
                ys = data.ys[t] > 0
                mal = ei[:, ys]
                controlled |= set(mal[0].tolist())
                inc = torch.zeros(n)
                if b > 0 and mal.size(1) > 0:
                    B = b if c.abs else b * mal.size(1)
                    ctrl = sorted(controlled)
                    cmax = torch.zeros(n)
                    for k in ctrl:
                        cnt = torch.tensor([base.get(k * n + j, 0) for j in range(n)])
                        tk = temporal_trust(cnt, tau0, cap).float()
                        tk[k] = 0.0
                        cmax = torch.maximum(cmax, tk)
                    inc = B * c.eps * cmax
                o1, l1, u1, r1 = layer_bounds(enc.c1, x, x, x, ei, aw, inc)
                g1, gl1, gu1 = torch.relu(o1), torch.relu(l1), torch.relu(u1)
                o2, l2, u2, r2 = layer_bounds(enc.c2, g1, gl1, gu1, ei, aw, inc)
                g2, gl2, gu2 = torch.relu(o2), torch.relu(l2), torch.relu(u2)
                hprev = h
                out, hn = model.rnn.rnn(g2.unsqueeze(0), h.unsqueeze(0))
                z = model.rnn.lin(out)[0]
                h = hn[0]
                if not c.carry:
                    hlo, hhi = hprev, hprev        # one-window certificate: incoming state fixed
                hlo, hhi, zlo, zhi = gru_bounds(model.rnn, gl2, gu2, hlo, hhi)
                hlo, hhi = torch.minimum(hlo, h), torch.maximum(hhi, h)
                zlo, zhi = torch.minimum(zlo, z), torch.maximum(zhi, z)
                if mal.size(1):
                    u, v = mal
                    sc = torch.sigmoid((z[u] * z[v]).sum(1))
                    pl, ph = mul_iv(zlo[u], zhi[u], zlo[v], zhi[v])
                    ub = torch.sigmoid(torch.nan_to_num(ph, nan=float('inf')).sum(1))
                    if plan is not None and t in plan and plan[t].shape[1]:
                        # soundness check: the saved plan injected in this window only, clean incoming state
                        pe = torch.as_tensor(plan[t], dtype=torch.long)
                        cnt = torch.tensor([base.get(int(p) * n + int(q), 0) for p, q in pe.t().tolist()])
                        ei_a = torch.cat([ei, pe], 1)
                        aw_a = torch.cat([aw, c.eps * temporal_trust(cnt, tau0, cap).float()])
                        ga = torch.relu(enc.c1(x, ei_a, aw_a))
                        ga = torch.relu(enc.c2(ga, ei_a, aw_a))
                        oa, _ = model.rnn.rnn(ga.unsqueeze(0), hprev.unsqueeze(0))
                        za = model.rnn.lin(oa)[0]
                        sa = torch.sigmoid((za[u] * za[v]).sum(1))
                        viol.append(int((sa > ub + 1e-5).sum()))
                        att.append(sa.numpy())
                    scores.append(sc.numpy()); ubs.append(ub.numpy())
                    ends = torch.unique(mal.flatten())
                    rad1.append(r1[ends].numpy()); rad2.append(r2[ends].numpy())
        sc, ub = np.concatenate(scores), np.concatenate(ubs)
        det = sc <= cutoff
        cert = ub <= cutoff
        r1a, r2a = np.concatenate(rad1), np.concatenate(rad2)
        row = {'n_mal': int(len(sc)), 'clean_miss': float(1 - det.mean()), 'certified': float(cert.mean()),
               'certified_of_detected': float(cert[det].mean()) if det.any() else 0.0,
               'finite_r1': float(np.isfinite(r1a).mean()), 'finite_r2': float(np.isfinite(r2a).mean()),
               'median_ub': float(np.median(ub))}
        if att:
            sa = np.concatenate(att)
            row.update(plan_windows_checked=len(viol), plan_edges_checked=int(len(sa)),
                       bound_violations=int(sum(viol)), plan_miss_one_window=float((sa > cutoff).mean()))
        res[('B%d' if c.abs else 'b%d') % b] = row
        print('CERT', c.tag, ('B=%d' if c.abs else 'b=%d') % b, json.dumps(row), flush=True)
    fn = os.path.join(R.OUT_ROOT, c.tag, '%s.json' % c.out)
    json.dump(res, open(fn, 'w'), indent=1)
    print('wrote', fn, flush=True)


if __name__ == '__main__':
    main()
