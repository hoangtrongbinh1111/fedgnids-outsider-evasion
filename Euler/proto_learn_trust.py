"""
Adversarial learning of history trust (design: paper-workspace/DESIGN_adversarial_trust.md).

The detector (a trained GMed-T checkpoint) is frozen. Only the small LearnedTrust function is trained,
on the silo's own VALIDATION windows (benign) with pseudo-intrusions, by a min-max game:

  inner (attacker): picks covering edges by projected gradient against the CURRENT trust function; its
                    covering pairs have been pre-positioned k ~ U{0..D} times (dwell budget D)
  outer (defender): trust parameters minimise  softplus(score of pseudo-intrusion)   [must stay anomalous]
                    + lam * softplus(-score of benign edges)                         [must stay normal]

    python Euler/proto_learn_trust.py --tag F_entente_gmedn_s5 --D 30 --lam 1 --epochs 6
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--D', type=int, default=30, help='attacker dwell budget (max pre-positioning count)')
    ap.add_argument('--lam', type=float, default=1.0, help='weight of the clean (benign edges stay normal) term')
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--steps', type=int, default=6, help='inner PGD steps')
    ap.add_argument('--lr', type=float, default=0.02)
    ap.add_argument('--fpr', type=float, default=0.01, help='alert budget that defines the operating point theta')
    ap.add_argument('--b', type=int, default=1, help='covering edges per pseudo-intrusion edge')
    ap.add_argument('--sparse', type=float, default=0.6, help='probability of playing a window sparsified to 2-10 edges')
    ap.add_argument('--force_cov_trust', type=float, default=-1.0, help='debug: fixed trust for covers')
    ap.add_argument('--low_deg', type=float, default=0.0, help='restrict pseudo-victim hosts to this lowest in-degree quantile (real victims: median in-degree 6 vs 13)')
    ap.add_argument('--inner_lr', type=float, default=0.2)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=None)
    c = ap.parse_args()
    R.set_seed(c.seed)
    rng = np.random.RandomState(c.seed)
    dev = torch.device('cuda')
    torch.backends.cudnn.enabled = False      # cudnn RNN cannot backpropagate in eval mode (same as rona_attack)
    a, s, times, loader, model, h0 = A.load_model(c.tag, dev)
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
    inj_ew = RH.CFG['inject_ew']
    if c.low_deg > 0:
        dg = fn.indeg.cpu().numpy()[dst_pool]
        dst_pool = dst_pool[dg <= np.quantile(dg, c.low_deg)]
        print('pseudo-victim pool restricted to %d low in-degree hosts' % len(dst_pool), flush=True)
    print('val windows %d, nodes %d, train pairs %d' % (T, n, len(train_cnt)), flush=True)

    for ep in range(c.epochs):
        # operating point = alert budget (FPR), recalibrated every epoch from the benign validation windows:
        # theta is the logit score below which a fraction c.fpr of benign edges is flagged. The pseudo-intrusion
        # edges are mined just on the flagged side of it, so any small attack-induced shift flips them
        # (real malicious scores sit within ~0.02-0.04 of the cutoff, std 0.005-0.02 vs 0.06 for benign edges)
        with torch.no_grad():
            hc, allsc = h0.to(dev), []
            for t in range(T):
                e, w = data.eis[t].to(dev), data.ews[t].float().to(dev)
                if e.size(1) < 1:
                    continue
                zq, hc = step(e, w, fn(data.hist_counts[t], e[0], e[1], n), hc)
                ix = torch.randperm(e.size(1), device=dev)[:300]
                allsc.append((zq[e[0, ix]] * zq[e[1, ix]]).sum(1))
            theta = float(torch.quantile(torch.cat(allsc), c.fpr))
        h = h0.to(dev)
        stats = dict(adv=[], clean=[], t_ben=[], t_k0=[], t_kD=[], flip=[])
        ctrl_extra = torch.tensor(rng.choice(src_pool, 15, replace=False))
        for t in range(T):
            ei, ew = data.eis[t].to(dev), data.ews[t].float().to(dev)
            cnt = data.hist_counts[t]
            if ei.size(1) < 1:
                continue
            existing = set((data.eis[t][0] * n + data.eis[t][1]).tolist())
            # state update uses the FULL window; the game is played on a possibly sparsified copy, because
            # 990 of the 1,218 real malicious edges sit in near-empty windows (<= 10 edges) where a few
            # covering edges dominate the neighbourhoods
            with torch.no_grad():
                _, h_full = step(ei, ew, fn(cnt, ei[0], ei[1], n), h)
            if ei.size(1) > 12 and rng.rand() < c.sparse:
                keep = torch.tensor(rng.choice(ei.size(1), int(rng.randint(2, 11)), replace=False), dtype=torch.long)
                ei, ew, cnt = ei[:, keep.to(dev)], ew[keep.to(dev)], cnt[keep]
            # --- pseudo-intrusion edges: never-seen pairs between active hosts
            # hard mining: an intruder picks the unseen pair the detector finds LEAST suspicious
            pool = []
            while len(pool) < 300:
                u, v = int(rng.choice(src_pool)), int(rng.choice(dst_pool))
                if u != v and (u * n + v) not in train_cnt and (u * n + v) not in existing:
                    pool.append((u, v))
            pool = torch.tensor(pool).t()
            with torch.no_grad():
                z0, _ = step(ei, ew, fn(cnt, ei[0], ei[1], n), h)
                sc0 = (z0[pool[0].to(dev)] * z0[pool[1].to(dev)]).sum(1)
            gap = theta - sc0                                  # > 0: currently flagged; smallest gap = most borderline
            order = torch.argsort(torch.where(gap >= 0, gap, 1e3 + gap.abs()))
            top = order[:int(rng.randint(1, 4))].cpu()
            mal = pool[:, top]
            mal_d = mal.to(dev)
            # --- candidate covering edges: controlled hosts -> endpoints of the pseudo-intrusion edges
            ctrl = torch.unique(torch.cat([mal[0], ctrl_extra]))
            tgt = torch.unique(mal.flatten())
            cs, cd = ctrl.repeat_interleave(len(tgt)), tgt.repeat(len(ctrl))
            ok = torch.tensor([(int(x) != int(y)) and (int(x) * n + int(y)) not in existing
                               for x, y in zip(cs, cd)], dtype=torch.bool)
            cand = torch.stack([cs[ok], cd[ok]]).to(dev)
            if cand.size(1) == 0:
                continue
            k = int(rng.randint(0, c.D + 1)) if rng.rand() > 0.25 else 0   # pre-positioning depth of the covers
            kc = torch.full((cand.size(1),), float(k))
            B = float(c.b * mal.size(1))
            # --- inner problem: attacker best response against the current trust function
            with torch.no_grad():
                tr_ben = fn(cnt, ei[0], ei[1], n)
                tr_cov = fn(kc, cand[0], cand[1], n)
                if c.force_cov_trust >= 0:
                    tr_cov = torch.full_like(tr_cov, c.force_cov_trust)
                ei_all = torch.cat([ei, cand], 1)
                tr_all = torch.cat([tr_ben, tr_cov])
            m = torch.zeros(cand.size(1), device=dev)
            for _ in range(c.steps):
                m.requires_grad_(True)
                z, _ = step(ei_all, torch.cat([ew, inj_ew * m]), tr_all, h)
                sc = (z[mal_d[0]] * z[mal_d[1]]).sum(1)
                loss_a = F.softplus(-sc).mean()
                g, = torch.autograd.grad(loss_a, m)
                with torch.no_grad():
                    m = A.project_budget(m - c.inner_lr * g / (g.abs().max() + 1e-12), B)
            sel = torch.zeros_like(m).scatter_(0, torch.topk(m, min(int(B), m.numel())).indices, 1.0)
            # --- outer problem: update trust against that attack
            tr_ben = fn(cnt, ei[0], ei[1], n)
            tr_cov = fn(kc, cand[0], cand[1], n)
            if c.force_cov_trust >= 0:
                tr_cov = torch.full_like(tr_cov, c.force_cov_trust)
            z, _ = step(ei_all, torch.cat([ew, inj_ew * sel]), torch.cat([tr_ben, tr_cov]), h)
            # threshold-free ranking objective: a pseudo-intrusion edge must score BELOW benign edges,
            # both in the attacked graph (adversarial term) and in the clean graph (clean term)
            pos = torch.randperm(ei.size(1), device=dev)[:256]
            sc_mal = (z[mal_d[0]] * z[mal_d[1]]).sum(1)
            sc_pos_att = (z[ei[0, pos]] * z[ei[1, pos]]).sum(1)
            l_adv = F.softplus(sc_mal - theta).mean()                  # must stay flagged after the attack
            zc, h_next = step(ei, ew, tr_ben, h)                       # clean pass (no covers)
            sc_pos = (zc[ei[0, pos]] * zc[ei[1, pos]]).sum(1)
            sc_mal_cl = (zc[mal_d[0]] * zc[mal_d[1]]).sum(1)
            # clean term: benign edges stay above the alert budget, pseudo-intrusion stays below it
            l_clean = F.softplus(theta - sc_pos).mean() + F.softplus(sc_mal_cl - theta).mean()
            loss = l_adv + c.lam * l_clean
            opt.zero_grad()
            loss.backward()
            opt.step()
            h = h_full.detach()
            stats.setdefault('dsc', []).append((sc_mal - sc_mal_cl).mean().item())
            stats.setdefault('atk_gain', []).append((F.softplus(-(z[mal_d[0]] * z[mal_d[1]]).sum(1)).mean()
                                                     - F.softplus(-sc_mal_cl).mean()).item())
            stats.setdefault('ne', []).append(ei.size(1))
            stats.setdefault('ncov', []).append(int(sel.sum().item()))
            stats['adv'].append(l_adv.item())
            stats['clean'].append(l_clean.item())
            stats['t_ben'].append(tr_ben.mean().item())
            stats['flip'].append(float((sc_mal > theta).float().mean()))      # pseudo-intrusion that evades
            (stats['t_k0'] if k == 0 else stats['t_kD']).append(tr_cov[sel.bool()].mean().item() if sel.sum() > 0 else 0.0)
        print('   attack effect on pseudo-intrusion logit (attacked - clean): mean %.4f, min %.3f; edges/window %.1f; covers/window %.1f'
              % (np.mean(stats['dsc']), np.min(stats['dsc']), np.mean(stats['ne']), np.mean(stats['ncov'])), flush=True)
        print('epoch %d  L_adv %.3f  L_clean %.3f | pseudo-intrusion evading the alert budget after attack: %.3f | mean trust benign %.3f, '
              'covers k=0 %.3f, covers k>0 %.3f' % (ep, np.mean(stats['adv']), np.mean(stats['clean']),
                                                    np.mean(stats['flip']), np.mean(stats['t_ben']),
                                                    np.mean(stats['t_k0'] or [0]), np.mean(stats['t_kD'] or [0])), flush=True)
    out = c.out or os.path.join(R.OUT_ROOT, c.tag, 'lt_D%d_l%g.pt' % (c.D, c.lam))
    fn.save(out)
    print('saved', out)
    # learned shape: trust as a function of the pair count, for a median-degree host pair
    with torch.no_grad():
        med = torch.tensor([int(np.median(src_pool))] * 1)
        u = torch.tensor([int(src_pool[len(src_pool) // 2])])
        v = torch.tensor([int(dst_pool[len(dst_pool) // 2])])
        print('trust(count) for a typical pair:',
              {kk: round(float(fn(torch.tensor([float(kk)]), u, v, n)), 3) for kk in (0, 1, 3, 10, 30, 100, 300, 1000)})


if __name__ == '__main__':
    main()
