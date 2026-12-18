"""
Campaign-level RL attacker (REINFORCE) against a history-trust defence.

Greedy per-window PGD spends the same budget in every window. The real attack is sequential: covering edges of
window t change the GRU state that later windows inherit, so *when* the budget is spent matters. The policy
chooses, for each window of an L-window campaign, how many covering edges (0..bmax) to place, under a campaign
budget of L*b edges in total; PGD then picks which edges. Reward = fraction of the recurring malicious pairs that
end up below the alert threshold theta (calibrated on benign scores at --fpr) in the final window.
Baseline: uniform allocation (b per window). Defences: hand-set GMed-T (kappa), or a learned-trust checkpoint.

    python Euler/rl_attacker.py --tag F_entente_gmedn_s5 --k 30 --defence hand --kappa 3
    python Euler/rl_attacker.py --tag F_entente_gmedn_s5 --k 30 --defence learned --ckpt Exps/rona/F_entente_gmedn_s5/lt_mu4.pt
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--k', type=int, default=30, help='pre-positioned familiarity of the covering edges')
    ap.add_argument('--defence', default='hand', choices=['hand', 'learned'])
    ap.add_argument('--kappa', type=float, default=3)
    ap.add_argument('--ckpt', default=None)
    ap.add_argument('--L', type=int, default=8)
    ap.add_argument('--b', type=int, default=1)
    ap.add_argument('--bmax', type=int, default=3)
    ap.add_argument('--fpr', type=float, default=0.01)
    ap.add_argument('--steps', type=int, default=8)
    ap.add_argument('--inner_lr', type=float, default=0.5)
    ap.add_argument('--iters', type=int, default=60, help='policy-gradient iterations')
    ap.add_argument('--batch', type=int, default=4, help='campaigns per iteration')
    ap.add_argument('--eval_eps', type=int, default=40)
    ap.add_argument('--seed', type=int, default=0)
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
    step = A.Stepper(model, dev)
    inj_ew = RH.CFG['inject_ew']
    if c.defence == 'learned':
        lt = LearnedTrust.load(c.ckpt).to(dev)
        lt.set_stats(n, train_cnt)
        lt.eval()

        def trust(cnt, src, dst):
            return lt(cnt, src, dst, n)
    else:
        def trust(cnt, src, dst):
            return temporal_trust(cnt.cpu(), 0.1, c.kappa).float().to(dev)

    src_pool = np.unique([k // n for k in train_cnt])
    dst_pool = np.unique([k % n for k in train_cnt])
    deg = np.zeros(n)
    for kk, v in train_cnt.items():
        deg[kk % n] += v
    dst_pool = dst_pool[deg[dst_pool] <= np.quantile(deg[dst_pool], 0.25)]

    def win(t):
        return data.eis[t].to(dev), data.ews[t].float().to(dev), data.hist_counts[t]

    with torch.no_grad():                                   # alert threshold at the benign FPR
        hc, allsc = h0.to(dev), []
        for t in range(T):
            e, w, cn = win(t)
            if e.size(1) < 1:
                continue
            zq, hc = step(e, w, trust(cn, e[0], e[1]), hc)
            ix = torch.randperm(e.size(1), device=dev)[:300]
            allsc.append((zq[e[0, ix]] * zq[e[1, ix]]).sum(1))
        theta = float(torch.quantile(torch.cat(allsc), c.fpr))
    print('theta %.3f  defence %s  k=%d' % (theta, c.defence, c.k), flush=True)

    # fixed set of evaluation campaigns (start window, malicious pairs) shared by all policies
    starts = list(range(0, T - c.L, max(1, (T - c.L) // 25)))
    h_at = {}
    with torch.no_grad():
        hc = h0.to(dev)
        for t in range(T):
            h_at[t] = hc
            e, w, cn = win(t)
            if e.size(1) >= 1:
                _, hc = step(e, w, trust(cn, e[0], e[1]), hc)

    def make_campaign(t0, r):
        wins = [win(t) for t in range(t0, t0 + c.L)]
        union = set()
        for t in range(t0, t0 + c.L):
            union |= set((data.eis[t][0] * n + data.eis[t][1]).tolist())
        pool = []
        while len(pool) < 200:
            u, v = int(r.choice(src_pool)), int(r.choice(dst_pool))
            if u != v and (u * n + v) not in train_cnt and (u * n + v) not in union:
                pool.append((u, v))
        pool = torch.tensor(pool).t()
        e0, w0, c0 = wins[0]
        with torch.no_grad():
            z0, _ = step(e0, w0, trust(c0, e0[0], e0[1]), h_at[t0])
            sc0 = (z0[pool[0].to(dev)] * z0[pool[1].to(dev)]).sum(1)
        gap = theta - sc0
        order = torch.argsort(torch.where(gap >= 0, gap, 1e3 + gap.abs()))
        mal = pool[:, order[:2].cpu()]
        ctrl = torch.unique(torch.cat([mal[0], torch.tensor(r.choice(src_pool, 15, replace=False))]))
        tgt = torch.unique(mal.flatten())
        return wins, mal, ctrl, tgt, union

    def run(t0, camp, alloc):
        """Roll out one campaign; alloc[i] = number of covering edges in window i. Returns miss fraction."""
        wins, mal, ctrl, tgt, union = camp
        mal_d = mal.to(dev)
        h = h_at[t0]
        sc = None
        for i, (ei, ew, cn) in enumerate(wins):
            ex = set((ei[0] * n + ei[1]).tolist())
            cs, cd = ctrl.repeat_interleave(len(tgt)), tgt.repeat(len(ctrl))
            ok = torch.tensor([(int(x) != int(y)) and (int(x) * n + int(y)) not in ex for x, y in zip(cs, cd)],
                              dtype=torch.bool)
            cand = torch.stack([cs[ok], cd[ok]]).to(dev)
            B = float(alloc[i] * mal.size(1))
            if ei.size(1) < 1 or cand.size(1) == 0 or B <= 0:
                if ei.size(1) >= 1:
                    z, h = step(ei, ew, trust(cn, ei[0], ei[1]), h)
                    sc = (z[mal_d[0]] * z[mal_d[1]]).sum(1)
                continue
            with torch.no_grad():
                tr_all = torch.cat([trust(cn, ei[0], ei[1]),
                                    trust(torch.full((cand.size(1),), float(c.k)), cand[0], cand[1])])
                ei_all = torch.cat([ei, cand], 1)
            m = torch.zeros(cand.size(1), device=dev)
            for _ in range(c.steps):
                m.requires_grad_(True)
                z, _ = step(ei_all, torch.cat([ew, inj_ew * m]), tr_all, h)
                la = F.softplus(-(z[mal_d[0]] * z[mal_d[1]]).sum(1)).mean()
                g, = torch.autograd.grad(la, m)
                with torch.no_grad():
                    m = A.project_budget(m - c.inner_lr * g / (g.abs().max() + 1e-12), B)
            sel = torch.zeros_like(m).scatter_(0, torch.topk(m, min(int(B), m.numel())).indices, 1.0)
            with torch.no_grad():
                z, h = step(ei_all, torch.cat([ew, inj_ew * sel]), tr_all, h)
                sc = (z[mal_d[0]] * z[mal_d[1]]).sum(1)
        return float((sc > theta).float().mean()) if sc is not None else 0.0   # high score = normal-looking = evades

    # policy: logits over {0..bmax} per window position, conditioned on (position, log #edges of the window)
    pol = torch.nn.Sequential(torch.nn.Linear(3, 16), torch.nn.Tanh(), torch.nn.Linear(16, c.bmax + 1)).to(dev)
    opt = torch.optim.Adam(pol.parameters(), lr=0.05)

    def feats(camp):
        return torch.tensor([[i / c.L, np.log1p(w[0].size(1)) / 8.0, 1.0 if w[0].size(1) <= 10 else 0.0]
                             for i, w in enumerate(camp[0])], dtype=torch.float, device=dev)

    def sample_alloc(camp, greedy=False):
        lg = pol(feats(camp))
        pr = torch.softmax(lg, 1)
        a = pr.argmax(1) if greedy else torch.multinomial(pr, 1).squeeze(1)
        lp = torch.log(pr.gather(1, a[:, None]).squeeze(1) + 1e-9).sum()
        a = a.cpu().numpy().copy()
        tot = c.L * c.b                                      # campaign budget: never more than L*b edges in total
        while a.sum() > tot:
            a[np.argmax(a)] -= 1
        return a, lp

    def evaluate(mode, r_seed=123):
        r = np.random.RandomState(r_seed)
        res = []
        for e in range(c.eval_eps):
            t0 = starts[e % len(starts)]
            camp = make_campaign(t0, r)
            alloc = np.full(c.L, c.b) if mode == 'uniform' else (np.zeros(c.L, int) if mode == 'none' else
                                                                  sample_alloc(camp, greedy=True)[0])
            res.append(run(t0, camp, alloc))
        return float(np.mean(res))

    print('baseline  no attack miss %.3f | uniform miss %.3f' % (evaluate('none'), evaluate('uniform')), flush=True)
    for it in range(c.iters):
        r_ep, lps, rews = np.random.RandomState(c.seed * 1000 + it), [], []
        for _ in range(c.batch):
            t0 = starts[int(r_ep.randint(len(starts)))]
            camp = make_campaign(t0, r_ep)
            alloc, lp = sample_alloc(camp)
            rews.append(run(t0, camp, alloc))
            lps.append(lp)
        rews = np.array(rews)
        adv = rews - rews.mean()
        loss = -sum(float(a) * lp for a, lp in zip(adv, lps)) / len(lps)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 10 == 9:
            print('iter %d  sampled reward %.3f | greedy-policy eval miss %.3f' % (it, rews.mean(), evaluate('policy')),
                  flush=True)
    print('FINAL defence=%s k=%d : none %.3f  uniform %.3f  RL %.3f' % (
        c.defence, c.k, evaluate('none'), evaluate('uniform'), evaluate('policy')), flush=True)


if __name__ == '__main__':
    main()
