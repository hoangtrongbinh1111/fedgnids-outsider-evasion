'''
Adaptive covering-edge attack against a MODEL POOL (expected-loss / EOT over models), additive to rona_attack.py.

The defender keeps K independently trained GMed-T models and scores with a secret draw (or the pool mean). The
attacker knows all K models but not the draw: PGD on the continuous edge mask minimises the MEAN over models of the
malicious-edge loss softplus(-(score_k - logit(cutoff_k))). Candidate construction, trust (probation, familiar cover),
budget projection and Bernoulli discretisation are those of rona_attack.attack (default branch: control=src,
cand=all, appended edge weights). Plans are saved as plan_pool_b<b><suffix>.pt in Exps/rona/_pool.

    ENT_BUCKET=24 python Euler/rona_attack_pool.py --tags F_entente_gmedn_s0,...,F_entente_gmedn_s9 --budgets 1 \
        --plugin_trust frozen --tau0 0.1 --cap 30 --fam_count 9 --suffix _all10
'''
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# --tau0/--cap are consumed by rona_attack_b (installs the override in load_model)
import rona_attack_b  # noqa: F401,E402
import rona_attack as A  # noqa: E402
import rona_run as R  # noqa: E402
import spinup  # noqa: E402
import models.robust_conv_ext as X  # noqa: E402
from loaders import rona_hooks as RH  # noqa: E402
from models.euler_detector import DetectorEncoder  # noqa: E402
from models.robust_conv import temporal_trust  # noqa: E402


def pool_attack(models, hvals, times, s, loader, device, budget, steps, samples, lr, seed, base_counts, shift, agg='mean'):
    g = torch.Generator(device='cpu').manual_seed(seed)
    RH.CFG['inject']['test'] = {}
    for m_ in models:
        DetectorEncoder.load_new_data(m_.gcns, loader, R.data_kwargs(times, 'test', 'All', s.mc))
    data = models[0].gcns.module.data
    n = data.num_nodes
    steppers = [A.Stepper(m_, device) for m_ in models]
    lcs = [float(np.log(float(m_.cutoff) / (1 - float(m_.cutoff)))) if shift else 0.0 for m_ in models]
    tau0, cap = RH.CFG['tau0'], RH.CFG['cap']
    inj_ew = RH.CFG['inject_ew']
    controlled, plan, log = set(), {}, []
    hs = [h.to(device) for h in hvals]
    K = len(models)
    for t in range(data.T):
        RH.CUR_HR = RH.hour_of(t)
        ei = data.eis[t].to(device)
        ew = data.ews[t].float().to(device)
        tr = data.trust[t].float().to(device)
        ys = data.ys[t] > 0
        mal = data.eis[t][:, ys]
        if mal.size(1) == 0 or budget == 0:
            with torch.no_grad():
                hs = [st(ei, ew, tr, h)[1] for st, h in zip(steppers, hs)]
            controlled |= set(mal.flatten().tolist())
            continue
        controlled |= set(mal[0].tolist())
        ctrl = torch.tensor(sorted(controlled))
        tgt = torch.arange(n)
        src = ctrl.repeat_interleave(len(tgt))
        dst = tgt.repeat(len(ctrl))
        existing = set((data.eis[t][0] * n + data.eis[t][1]).tolist())
        ok = torch.tensor([(int(a) != int(b)) and (int(a) * n + int(b) not in existing) for a, b in zip(src, dst)])
        cand = torch.stack([src[ok], dst[ok]]).to(device)
        if cand.size(1) == 0:
            with torch.no_grad():
                hs = [st(ei, ew, tr, h)[1] for st, h in zip(steppers, hs)]
            plan[t] = np.zeros((2, 0), dtype=np.int64)
            log.append({'t': t, 'n_mal': int(mal.size(1)), 'n_inj': 0})
            continue
        cnt = torch.tensor([base_counts.get(int(a) * n + int(b), 0) for a, b in cand.t().tolist()])
        if RH.CFG.get('inject_familiar'):
            cnt = cnt.clamp(min=int(RH.CFG.get('fam_count') or cap))
        ctr = temporal_trust(cnt, tau0, cap).float().to(device)
        B = float(budget * mal.size(1))
        mal_d = mal.to(device)
        ei_all = torch.cat([ei, cand], 1)
        tr_all = torch.cat([tr, ctr])

        def loss_k(k, mask):
            z, _ = steppers[k](ei_all, torch.cat([ew, inj_ew * mask]), tr_all, hs[k])
            sc = (z[mal_d[0]] * z[mal_d[1]]).sum(1)
            return torch.nn.functional.softplus(-(sc - lcs[k])).mean(), torch.sigmoid(sc)

        def mean_loss(mask):
            ls = torch.stack([loss_k(k, mask)[0] for k in range(K)])
            return ls.mean() if agg == 'mean' else ls.max()

        m = torch.zeros(cand.size(1), device=device)
        for _ in range(steps):
            gr = torch.zeros_like(m)
            if agg == 'mean':
                for k in range(K):                       # accumulate per-model gradients (memory)
                    mk = m.detach().clone().requires_grad_(True)
                    l, _ = loss_k(k, mk)
                    gk, = torch.autograd.grad(l / K, mk)
                    gr += gk
            else:
                mk = m.detach().clone().requires_grad_(True)
                gk, = torch.autograd.grad(mean_loss(mk), mk)
                gr += gk
            with torch.no_grad():
                m = A.project_budget(m - lr * gr / (gr.abs().max() + 1e-12), B)
        with torch.no_grad():
            best_m, best_loss = None, float('inf')
            mc = m.cpu()
            trials = [torch.zeros_like(mc).scatter_(0, torch.topk(mc, min(int(B), mc.numel())).indices, 1.0)]
            for _ in range(samples):
                bern = torch.bernoulli(mc, generator=g)
                if bern.sum() > B:
                    keep = torch.topk(mc * bern, int(B)).indices
                    bern = torch.zeros_like(mc).scatter_(0, keep, 1.0)
                trials.append(bern)
            for bm in trials:
                l = mean_loss(bm.to(device)).item()
                if l < best_loss:
                    best_loss, best_m = l, bm
            sel = best_m.bool()
            chosen = cand[:, sel.to(device)].cpu()
            pc = [float(loss_k(k, torch.zeros_like(m))[1].mean()) for k in range(K)]
            pa = [float(loss_k(k, best_m.to(device))[1].mean()) for k in range(K)]
            hs = [steppers[k](ei_all, torch.cat([ew, inj_ew * best_m.to(device)]), tr_all, hs[k])[1] for k in range(K)]
        plan[t] = chosen.numpy()
        log.append({'t': t, 'n_mal': int(mal.size(1)), 'n_inj': int(sel.sum()), 'p_clean': float(np.mean(pc)), 'p_adv': float(np.mean(pa))})
        print('t=%d n_mal=%d n_inj=%d p_clean=%.3f p_adv=%.3f' % (t, mal.size(1), int(sel.sum()), np.mean(pc), np.mean(pa)), flush=True)
    return plan, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tags', required=True)
    ap.add_argument('--budgets', type=int, nargs='+', default=[1])
    ap.add_argument('--steps', type=int, default=60)
    ap.add_argument('--samples', type=int, default=20)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--plugin_trust', default='frozen')
    ap.add_argument('--fam_count', type=int, default=9)
    ap.add_argument('--shift', type=int, default=1, help='1: loss relative to each model cutoff')
    ap.add_argument('--agg', default='mean', choices=['mean', 'max'])
    ap.add_argument('--suffix', default='')
    c = ap.parse_args()
    R.set_seed(c.seed)
    torch.backends.cudnn.enabled = False
    device = torch.device('cuda')
    tags = c.tags.split(',')
    models, h0s = [], []
    for tg in tags:
        a, s, times, loader, model, h0 = A.load_model(tg, device)
        models.append(model)
        h0s.append(h0)
    RH.CFG.update(trust=True, trust_mode=c.plugin_trust, inject_familiar=True, fam_count=c.fam_count)
    hist = RH.HISTORY['All']
    base_counts = hist['train'] + hist['val'] + RH.EXTRA_TEST_COUNTS
    hvals = []
    for model, h0 in zip(models, h0s):
        hv, _ = spinup.get_cutoff(model, h0, times, {'val_nratio': 1}, s.fpweight, False, device, 'All', s.mc)
        hvals.append(hv)
    print('pool of %d models, cutoffs %s, tau0=%g cap=%g famk=%d' % (
        len(models), [round(float(m.cutoff), 3) for m in models], RH.CFG['tau0'], RH.CFG['cap'], c.fam_count), flush=True)
    out = os.path.join(R.OUT_ROOT, '_pool')
    for b in c.budgets:
        t0 = time.time()
        X.ATTACK_SURROGATE = True
        try:
            plan, log = pool_attack(models, hvals, times, s, loader, device, b, c.steps, c.samples, 0.2, c.seed, base_counts, c.shift, c.agg)
        finally:
            X.ATTACK_SURROGATE = False
        torch.save(plan, os.path.join(out, 'plan_pool_b%d%s.pt' % (b, c.suffix)))
        json.dump({'log': log, 'time': time.time() - t0, 'tags': tags},
                  open(os.path.join(out, 'plan_pool_b%d%s.json' % (b, c.suffix)), 'w'))
        print('DONE b=%d time %.0fs' % (b, time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
