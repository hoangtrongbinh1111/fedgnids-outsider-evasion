"""
Campaign-level (sequential) adversarial learning of history trust.

The real attack is a sequential decision problem: covering edges of window t change the GRU state that all
later windows inherit, and the malicious pairs recur over many consecutive windows. Single-window training
(proto_learn_trust.py) gives the attacker ~0.003 logit of leverage (real: 0.03-0.08), so it learns nothing.
Here every episode is L consecutive windows with a recurring pseudo-campaign; gradients of the defender
flow through the attacked recurrent trajectory.

  inner (attacker, per window, greedy PGD against the current trust and the CURRENT attacked state)
  outer (defender)  sum_t  softplus(score_t(pseudo-intrusion, attacked) - theta)            [stay flagged]
                         + lam * ( softplus(theta - benign score, clean) + softplus(pseudo score, clean - theta) )

theta is the alert-budget operating point (benign FPR = --fpr), recalibrated each epoch. No tau0 / kappa / cap.

    python Euler/proto_learn_trust_ep.py --tag F_entente_gmedn_s5 --D 30 --L 8 --epochs 8
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rona_attack as A
import rona_run as R
from learned_trust import LearnedTrust
from loaders import rona_hooks as RH
from models.robust_conv import temporal_trust


def window_cand(ctrl, tgt, existing, n):
    cs, cd = ctrl.repeat_interleave(len(tgt)), tgt.repeat(len(ctrl))
    ok = torch.tensor([(int(x) != int(y)) and (int(x) * n + int(y)) not in existing for x, y in zip(cs, cd)],
                      dtype=torch.bool)
    return torch.stack([cs[ok], cd[ok]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--D', type=int, default=30)
    ap.add_argument('--L', type=int, default=8, help='episode length (consecutive windows)')
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--fpr', type=float, default=0.01)
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--steps', type=int, default=8)
    ap.add_argument('--inner_lr', type=float, default=0.5)
    ap.add_argument('--lr', type=float, default=0.02)
    ap.add_argument('--b', type=int, default=1)
    ap.add_argument('--sparse', type=float, default=0.7)
    ap.add_argument('--low_deg', type=float, default=0.25)
    ap.add_argument('--mu', type=float, default=0.0, help='weight of the anchor term: benign scores stay close to the deployed (hand-set trust) detector')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=None)
    c = ap.parse_args()
    R.set_seed(c.seed)
    rng = np.random.RandomState(c.seed)
    dev = torch.device('cuda')
    torch.backends.cudnn.enabled = False
    _, s, times, loader, model, h0 = A.load_model(c.tag, dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    A.DetectorEncoder.load_new_data(model.gcns, loader, R.data_kwargs(times, 'val', 'All', s.mc))
    data = model.gcns.module.data
    n, T = data.num_nodes, data.T
    train_cnt = RH.HISTORY['All']['train']
    fn = LearnedTrust().to(dev)
    fn.set_stats(n, train_cnt)
    step = A.Stepper(model, dev)
    opt = torch.optim.Adam(fn.parameters(), lr=c.lr)
    src_pool = np.unique([k // n for k in train_cnt])
    dst_pool = np.unique([k % n for k in train_cnt])
    if c.low_deg > 0:
        dg = fn.indeg.cpu().numpy()[dst_pool]
        dst_pool = dst_pool[dg <= np.quantile(dg, c.low_deg)]
    inj_ew = RH.CFG['inject_ew']
    print('val windows %d, nodes %d, pseudo-victim pool %d hosts' % (T, n, len(dst_pool)), flush=True)

    def full_window(t):
        return data.eis[t].to(dev), data.ews[t].float().to(dev), data.hist_counts[t]

    for ep in range(c.epochs):
        with torch.no_grad():                                         # alert-budget operating point theta
            hc, allsc = h0.to(dev), []
            for t in range(T):
                e, w, cn = full_window(t)
                if e.size(1) < 1:
                    continue
                zq, hc = step(e, w, fn(cn, e[0], e[1], n), hc)
                ix = torch.randperm(e.size(1), device=dev)[:300]
                allsc.append((zq[e[0, ix]] * zq[e[1, ix]]).sum(1))
            theta = float(torch.quantile(torch.cat(allsc), c.fpr))
        h_full = h0.to(dev)
        stats = dict(adv=[], clean=[], evade=[], dsc=[], t_ben=[], t_k0=[], t_kD=[])
        ctrl_extra = torch.tensor(rng.choice(src_pool, 15, replace=False))
        t = 0
        while t < T:
            chunk = list(range(t, min(t + c.L, T)))
            wins = []
            for tt in chunk:
                ei, ew, cn = full_window(tt)
                if ei.size(1) < 1:
                    wins.append(None)
                    continue
                if ei.size(1) > 12 and rng.rand() < c.sparse:
                    kp = torch.tensor(rng.choice(ei.size(1), int(rng.randint(2, 11)), replace=False), dtype=torch.long)
                    ei, ew, cn = ei[:, kp.to(dev)], ew[kp.to(dev)], cn[kp]
                wins.append((ei, ew, cn, set((data.eis[tt][0] * n + data.eis[tt][1]).tolist())))
            valid = [w for w in wins if w is not None]
            if not valid:
                t += c.L
                continue
            union = set().union(*[w[3] for w in valid])
            # --- recurring pseudo-campaign, mined at the first window just on the flagged side of theta
            pool = []
            while len(pool) < 300:
                u, v = int(rng.choice(src_pool)), int(rng.choice(dst_pool))
                if u != v and (u * n + v) not in train_cnt and (u * n + v) not in union:
                    pool.append((u, v))
            pool = torch.tensor(pool).t()
            e0, w0, c0 = valid[0][0], valid[0][1], valid[0][2]
            with torch.no_grad():
                z0, _ = step(e0, w0, fn(c0, e0[0], e0[1], n), h_full)
                sc0 = (z0[pool[0].to(dev)] * z0[pool[1].to(dev)]).sum(1)
            gap = theta - sc0
            order = torch.argsort(torch.where(gap >= 0, gap, 1e3 + gap.abs()))
            mal = pool[:, order[:int(rng.randint(1, 4))].cpu()]
            mal_d = mal.to(dev)
            ctrl = torch.unique(torch.cat([mal[0], ctrl_extra]))
            tgt = torch.unique(mal.flatten())
            k = int(rng.randint(0, c.D + 1)) if rng.rand() > 0.25 else 0
            B = float(c.b * mal.size(1))
            h_a, h_c, h_n = h_full.detach(), h_full.detach(), h_full.detach()
            loss, nl = 0.0, 0
            for tt, w in zip(chunk, wins):
                if w is None:
                    continue
                ei, ew, cn, existing = w
                cand = window_cand(ctrl, tgt, existing, n).to(dev)
                kc = torch.full((cand.size(1),), float(k))
                if cand.size(1) == 0:
                    continue
                # inner problem: greedy PGD against the current trust and the current ATTACKED state
                with torch.no_grad():
                    tr_ben0, tr_cov0 = fn(cn, ei[0], ei[1], n), fn(kc, cand[0], cand[1], n)
                    ei_all = torch.cat([ei, cand], 1)
                    tr_all0 = torch.cat([tr_ben0, tr_cov0])
                m = torch.zeros(cand.size(1), device=dev)
                for _ in range(c.steps):
                    m.requires_grad_(True)
                    z, _ = step(ei_all, torch.cat([ew, inj_ew * m]), tr_all0, h_a.detach())
                    la = F.softplus(-(z[mal_d[0]] * z[mal_d[1]]).sum(1)).mean()
                    g, = torch.autograd.grad(la, m)
                    with torch.no_grad():
                        m = A.project_budget(m - c.inner_lr * g / (g.abs().max() + 1e-12), B)
                sel = torch.zeros_like(m).scatter_(0, torch.topk(m, min(int(B), m.numel())).indices, 1.0)
                # outer problem: differentiate through the attacked and the clean trajectories
                tr_ben, tr_cov = fn(cn, ei[0], ei[1], n), fn(kc, cand[0], cand[1], n)
                za, h_a = step(ei_all, torch.cat([ew, inj_ew * sel]), torch.cat([tr_ben, tr_cov]), h_a)
                zc, h_c = step(ei, ew, tr_ben, h_c)
                pos = torch.randperm(ei.size(1), device=dev)[:256]
                sc_a = (za[mal_d[0]] * za[mal_d[1]]).sum(1)
                sc_c = (zc[mal_d[0]] * zc[mal_d[1]]).sum(1)
                sc_pos = (zc[ei[0, pos]] * zc[ei[1, pos]]).sum(1)
                l_adv = F.softplus(sc_a - theta).mean()
                if c.mu > 0:
                    with torch.no_grad():
                        zn, h_n = step(ei, ew, temporal_trust(cn, 0.1, 3).float().to(dev), h_n)
                        sc_nt = (zn[ei[0, pos]] * zn[ei[1, pos]]).sum(1)
                    l_fid = (sc_pos - sc_nt).abs().mean()
                else:
                    l_fid = 0.0
                l_cl = F.softplus(theta - sc_pos).mean() + F.softplus(sc_c - theta).mean()
                loss = loss + l_adv + c.lam * l_cl + c.mu * l_fid
                nl += 1
                stats['adv'].append(l_adv.item())
                stats['clean'].append(l_cl.item())
                stats['evade'].append(float((sc_a > theta).float().mean()))
                stats['dsc'].append((sc_a - sc_c).mean().item())
                stats['t_ben'].append(tr_ben.mean().item())
                if sel.sum() > 0:
                    (stats['t_k0'] if k == 0 else stats['t_kD']).append(tr_cov[sel.bool()].mean().item())
            if nl:
                opt.zero_grad()
                (loss / nl).backward()
                opt.step()
            with torch.no_grad():                                      # advance the shared full-window clean state
                for tt in chunk:
                    e, w_, cn_ = full_window(tt)
                    if e.size(1) >= 1:
                        _, h_full = step(e, w_, fn(cn_, e[0], e[1], n), h_full)
            t += c.L
        print('epoch %d  L_adv %.3f  L_clean %.3f | evading after attack %.3f | leverage (attacked-clean logit) %.4f | '
              'trust benign %.3f, covers k=0 %.3f, covers k>0 %.3f' % (
                  ep, np.mean(stats['adv']), np.mean(stats['clean']), np.mean(stats['evade']), np.mean(stats['dsc']),
                  np.mean(stats['t_ben']), np.mean(stats['t_k0'] or [0]), np.mean(stats['t_kD'] or [0])), flush=True)
    out = c.out or os.path.join(R.OUT_ROOT, c.tag, 'lt_ep_D%d.pt' % c.D)
    fn.save(out)
    print('saved', out)
    with torch.no_grad():
        u = torch.tensor([int(src_pool[len(src_pool) // 2])])
        v = torch.tensor([int(dst_pool[len(dst_pool) // 2])])
        print('trust(count) for a typical pair:',
              {kk: round(float(fn(torch.tensor([float(kk)]), u, v, n)), 3) for kk in (0, 1, 3, 10, 30, 100, 300)})


if __name__ == '__main__':
    main()
