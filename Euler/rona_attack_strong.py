'''
Stronger PGD wrapper around rona_attack.py (review round 3): more steps and random restarts.

Identical to rona_attack.attack (same candidates, loss, discretisation, stealth term) except that the
relaxed mask is optimised from STRONG_RESTARTS starting points (restart 0 = zero mask as in the default
attack, restarts >= 1 = random mask with sum B), each for --steps normalised-gradient steps, and the
discretised plan with the lowest loss over all restarts is kept per window. rona_attack.py is untouched;
this file only replaces rona_attack.attack at run time. Use a distinct --suffix.

    STRONG_RESTARTS=3 python Euler/rona_attack_strong.py --tag F_entente_gmedn_s5 --plugin_trust frozen \
        --budgets 10 --steps 200 --suffix _strong200r3
'''
import os
import sys
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rona_attack as A
import rona_run as R
from loaders import rona_hooks as RH
from models.euler_detector import DetectorEncoder
from models.robust_conv import temporal_trust
from rona_attack import Stepper, project_budget, recomputed_weights

RESTARTS = int(os.environ.get('STRONG_RESTARTS', '1'))


def attack(model, h0, times, s, loader, device, budget, steps=60, samples=20, lr=0.2, seed=0,
           base_counts=None, stealth=0.0, cutoff=0.5, margin=1.0, client='All', loss_type='bce', kappa=0.5,
           control='src', cand_mode='all', boost=False, boost_w=1.0, model_free=False, ctrl_silo=None, ctrl_n=0, ctrl_pick='random', ctrl_reach=0, reach_frac=1.0, seg_groups=0, seg_cross=0.0, protect_top=0, protect_mal=0):
    '''stealth > 0 adds  stealth * sum_c m_c * softplus(logit(cutoff) + 1 - score_c) / B:
    the attacker also wants every injected edge c to score above the detection cutoff,
    so that the covering edges themselves raise no alert.'''
    logit_cut = float(np.log(cutoff / (1 - cutoff)))
    g = torch.Generator(device='cpu').manual_seed(seed)
    RH.CFG['inject']['test'] = {}
    DetectorEncoder.load_new_data(model.gcns, loader, R.data_kwargs(times, 'test', client, s.mc))
    data = model.gcns.module.data
    # per-silo attack: only covering edges that this silo logs (one endpoint in the silo);
    # nodes outside the machine map never occur in the logs and belong to no silo
    silo_of = None if client in ('All', 'Fed') else (lambda v: str(RH.CFG['mc'].get(int(v))))
    n = data.num_nodes
    step = Stepper(model, device)
    tau0, cap, use_trust = RH.CFG['tau0'], RH.CFG['cap'], RH.CFG['trust']
    inj_ew = RH.CFG['inject_ew']
    ctrl_fixed = None
    if ctrl_silo is not None:
        # foothold-in-another-silo attacker: a fixed set of ctrl_n compromised hosts that all belong
        # to silo ctrl_silo replaces the sources of the malicious edges as the origin of covering edges
        pool = [v for v in range(n) if str(RH.CFG['mc'].get(int(v))) == str(ctrl_silo)]
        if ctrl_pick == 'random':
            pick = torch.randperm(len(pool), generator=torch.Generator().manual_seed(seed))[:ctrl_n].tolist()
        else:
            # hosts of this silo by number of distinct contacts over the test period: lowest, middle or highest
            deg = torch.zeros(n, dtype=torch.long)
            for e in data.eis:
                deg += torch.bincount(torch.unique(e[0] * n + e[1]) // n, minlength=n) + torch.bincount(torch.unique(e[0] * n + e[1]) % n, minlength=n)
            order = sorted(range(len(pool)), key=lambda i: (int(deg[pool[i]]), pool[i]))
            order = [i for i in order if deg[pool[i]] > 0]
            lo = {'low': 0, 'mid': max(0, len(order) // 2 - ctrl_n // 2), 'high': max(0, len(order) - ctrl_n)}[ctrl_pick]
            pick = order[lo:lo + ctrl_n]
        ctrl_fixed = torch.tensor(sorted(pool[i] for i in pick))
        print('ctrl_silo %s: %d of %d hosts' % (ctrl_silo, len(ctrl_fixed), len(pool)), flush=True)
    reach = None
    if ctrl_reach:
        # connectivity constraint: a controlled host can only add a connection to a host it contacts
        # at some time in the test period (a covering edge is then an existing pair in a new window)
        reach = set()
        for e in data.eis:
            reach |= set((e[0] * n + e[1]).tolist())
    # defender policy: no first-time connection may be opened INTO the protected hosts, either the
    # protect_top hosts with the largest in-degree or every host that is an endpoint of a malicious edge
    protected = set()
    if protect_top > 0:
        indeg = torch.zeros(n, dtype=torch.long)
        for e in data.eis:
            indeg += torch.bincount(torch.unique(e[0] * n + e[1]) % n, minlength=n)
        protected |= set(torch.topk(indeg, min(protect_top, n)).indices.tolist())
    if protect_mal:
        for e, y in zip(data.eis, data.ys):
            protected |= set(e[:, y > 0].flatten().tolist())
    if os.environ.get('ATT_ONLY_ESTAB'):
        # stress test of cold-start trust: the attacker may only place covers INTO destinations with at least
        # ATT_ONLY_ESTAB distinct history in-neighbours (train+val)
        _H = RH.HISTORY[client]
        _in = torch.zeros(n)
        for _k in set(_H['train']) | set(_H['val']):
            _in[int(_k) % n] += 1
        protected |= set(torch.nonzero(_in < float(os.environ['ATT_ONLY_ESTAB'])).flatten().tolist())
        print('ATT_ONLY_ESTAB: %d cold destinations blocked' % len(protected), flush=True)
    if protected:
        print('protected hosts: %d' % len(protected), flush=True)
    if os.environ.get('RANK_ONLY'):
        # diagnostic: in-degree rank (1 = busiest) of the endpoints of the malicious edges
        indeg_r = torch.zeros(n, dtype=torch.long)
        for e in data.eis:
            indeg_r += torch.bincount(torch.unique(e[0] * n + e[1]) % n, minlength=n)
        order = torch.argsort(indeg_r, descending=True).argsort()
        mal = set()
        for e, y in zip(data.eis, data.ys):
            mal |= set(e[:, y > 0].flatten().tolist())
        print('RANKS', sorted(int(order[v]) + 1 for v in mal), 'of', n, flush=True)
        raise SystemExit
    controlled = set()
    prior = set()       # endpoints of the malicious edges of earlier windows (hosts already reached)
    # causal trust keeps counting during the test phase, including the attacker's own earlier
    # covering edges (rona_hooks._attach_trust); the attacker plans with exactly those counts
    causal = use_trust and RH.CFG.get('trust_mode') == 'causal'
    seen = Counter()
    plan, log = {}, []
    h = h0.to(device)
    for t in range(data.T):
        RH.CUR_HR = RH.hour_of(t)
        ei = data.eis[t].to(device)
        ew = data.ews[t].float().to(device)
        tr = data.trust[t].float().to(device)
        keys_t = (data.eis[t][0] * n + data.eis[t][1]).tolist()
        if causal:
            tr = temporal_trust(torch.tensor([base_counts.get(k, 0) + seen[k] for k in keys_t]),
                                tau0, cap).float().to(device)
        ys = data.ys[t] > 0
        mal = data.eis[t][:, ys]
        if mal.size(1) == 0 or budget == 0:
            with torch.no_grad():
                _, h = step(ei, ew, tr, h)
            controlled |= set(mal.flatten().tolist())
            if causal:
                seen.update(set(keys_t))
            prior |= set(mal.flatten().tolist())
            continue
        # sources are compromised when they act; with control='both' the destinations of
        # malicious edges (hosts the intruder has reached) may also originate covering edges;
        # with control='reached' only hosts reached in earlier windows (plus current sources) may
        controlled |= set((mal.flatten() if control == 'both' else mal[0]).tolist())
        if control == 'reached':
            controlled |= prior
        ctrl = torch.tensor(sorted(controlled)) if ctrl_fixed is None else ctrl_fixed
        if boost:
            # existing connections of the controlled hosts in this window (malicious ones
            # included); selecting one raises its event weight to boost_w, with its own trust
            ew_t = data.ews[t].float()
            bidx = torch.nonzero(torch.isin(data.eis[t][0], ctrl) & (ew_t < boost_w)).flatten()
            if bidx.numel() == 0:
                with torch.no_grad():
                    _, h = step(ei, ew, tr, h)
                if causal:
                    seen.update(set(keys_t))
                prior |= set(mal.flatten().tolist())
                plan[t] = np.zeros((2, 0), dtype=np.int64)
                log.append({'t': t, 'n_mal': int(mal.size(1)), 'n_inj': 0, 'p_clean': float('nan'), 'p_adv': float('nan')})
                continue
            B = float(budget * mal.size(1))
            mal_d = mal.to(device)
            bidx_d = bidx.to(device)
            gain = (boost_w - ew[bidx_d]).clamp(min=0)

            def boosted_ew(mask):
                return ew.index_add(0, bidx_d, gain * mask)

            def loss_of(mask):
                z, _ = step(ei, boosted_ew(mask), tr, h)
                sc = (z[mal_d[0]] * z[mal_d[1]]).sum(1)
                if loss_type == 'cw':
                    loss = torch.relu(logit_cut + kappa - sc).mean()
                else:
                    loss = torch.nn.functional.softplus(-sc).mean()
                return loss, torch.sigmoid(sc)

            m = torch.zeros(bidx.numel(), device=device)
            for k in range(steps):
                m.requires_grad_(True)
                loss, _ = loss_of(m)
                gr, = torch.autograd.grad(loss, m)
                with torch.no_grad():
                    m = project_budget(m - lr * gr / (gr.abs().max() + 1e-12), B)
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
                    l, _ = loss_of(bm.to(device))
                    if l.item() < best_loss:
                        best_loss, best_m = l.item(), bm
                sel = best_m.bool()
                chosen = data.eis[t][:, bidx[sel]].cpu()
                _, p_clean = loss_of(torch.zeros_like(m))
                _, p_adv = loss_of(best_m.to(device))
                _, h = step(ei, boosted_ew(best_m.to(device)), tr, h)
            plan[t] = chosen.numpy()
            if causal:
                seen.update(set(keys_t))
            prior |= set(mal.flatten().tolist())
            log.append({'t': t, 'n_mal': int(mal.size(1)), 'n_inj': int(sel.sum()),
                        'n_mal_boosted': int(ys[bidx[sel]].sum()),
                        'p_clean': float(p_clean.mean()), 'p_adv': float(p_adv.mean())})
            continue
        if cand_mode == 'all':
            tgt = torch.arange(n)
        else:
            # focused candidate set: covering edges INTO the endpoints of the malicious edges of
            # window t ('endpoints'), or also into their in-neighbours ('pool', = greedy pool)
            ends = torch.unique(mal.flatten())
            if cand_mode == 'pool':
                ends = torch.unique(torch.cat([ends, data.eis[t][0][torch.isin(data.eis[t][1], ends)]]))
            tgt = ends
        src = ctrl.repeat_interleave(len(tgt))
        dst = tgt.repeat(len(ctrl))
        existing = set((data.eis[t][0] * n + data.eis[t][1]).tolist())
        ok = torch.tensor([(int(a) != int(b)) and (int(a) * n + int(b) not in existing)
                           and (silo_of is None or silo_of(a) == client or silo_of(b) == client)
                           and (reach is None or int(a) * n + int(b) in reach)
                           and int(b) not in protected
                           and (seg_groups <= 0 or (int(a) * 2654435761 % 2 ** 32) % seg_groups == (int(b) * 2654435761 % 2 ** 32) % seg_groups
                                or ((int(a) * 1000003 + int(b) * 9176 + seed * 7919) * 2654435761 % 2 ** 32) / 2 ** 32 < seg_cross)
                           and (reach_frac >= 1.0 or ((int(a) * 1000003 + int(b) * 9176 + seed * 7919) * 2654435761 % 2 ** 32) / 2 ** 32 < reach_frac)
                           for a, b in zip(src, dst)])
        cand = torch.stack([src[ok], dst[ok]]).to(device)
        if RH.CFG.get('cand_seen', 0) > 0 and base_counts is not None:
            # realistic familiar attacker (2026-12-10): covering edges only along host pairs that
            # really occur >= cand_seen times in the train+val history (no oracle trust)
            keep = torch.tensor([base_counts.get(int(a) * n + int(b), 0) >= RH.CFG['cand_seen']
                                 for a, b in cand.t().tolist()], dtype=torch.bool)
            cand = cand[:, keep.to(cand.device)] if keep.numel() else cand
        if cand.size(1) == 0:                      # nothing left to inject in this window
            with torch.no_grad():
                _, h = step(ei, ew, tr, h)
            if causal:
                seen.update(set(keys_t))
            prior |= set(mal.flatten().tolist())
            plan[t] = np.zeros((2, 0), dtype=np.int64)
            log.append({'t': t, 'n_mal': int(mal.size(1)), 'n_inj': 0, 'p_clean': float('nan'), 'p_adv': float('nan')})
            continue
        if use_trust:
            cnt = torch.tensor([base_counts.get(int(a) * n + int(b), 0) + seen[int(a) * n + int(b)]
                                for a, b in cand.t().tolist()])
            if RH.CFG.get('inject_familiar'):
                cnt = cnt.clamp(min=int(RH.CFG.get('fam_count') or cap))
            if RH.TRUST_FN is not None:       # learned trust: the attacker is white-box and uses the same function
                ctr = RH.TRUST_FN(cnt, cand[0].cpu(), cand[1].cpu(), n).detach().float().to(device)
            else:
                ctr = temporal_trust(cnt, tau0, cap).float().to(device)
        else:
            ctr = torch.ones(cand.size(1), device=device)
        B = float(budget * mal.size(1))
        mal_d = mal.to(device)
        ei_all = torch.cat([ei, cand], 1)
        tr_all = torch.cat([tr, ctr])
        if model_free:
            # baseline that uses no model: B candidates drawn uniformly at random
            k = int(min(B, cand.size(1)))
            pick = torch.randperm(cand.size(1), generator=g)[:k]
            best_m = torch.zeros(cand.size(1)).scatter_(0, pick, 1.0)
            with torch.no_grad():
                _, h = step(ei_all, torch.cat([ew, inj_ew * best_m.to(device)]), tr_all, h)
            chosen = cand[:, best_m.bool().to(device)].cpu()
            plan[t] = chosen.numpy()
            if causal:
                seen.update(set(keys_t) | set((chosen[0] * n + chosen[1]).tolist()))
            prior |= set(mal.flatten().tolist())
            log.append({'t': t, 'n_mal': int(mal.size(1)), 'n_inj': k, 'p_clean': float('nan'), 'p_adv': float('nan')})
            continue
        ew_plan, w_inj = ew, inj_ew
        if RH.CFG.get('recompute_ew'):
            # the log pipeline standardizes event counts per window after injection; the attacker
            # plans with the weights that result from injecting its full budget
            cnt_t = data.cnt[t].float()
            ew_plan, w_inj = recomputed_weights(cnt_t, int(min(B, cand.size(1))), RH.CFG['inject_cnt'])
            ew_plan, w_inj = ew_plan.to(device), float(w_inj)

        def loss_of(mask):
            z, _ = step(ei_all, torch.cat([ew_plan, w_inj * mask]), tr_all, h)
            sc = (z[mal_d[0]] * z[mal_d[1]]).sum(1)
            if loss_type == 'cw':
                # margin (Carlini-Wagner style) loss: only malicious edges still below
                # logit(cutoff) + kappa contribute, so effort goes to edges that can still flip
                loss = torch.relu(logit_cut + kappa - sc).mean()
            else:
                loss = torch.nn.functional.softplus(-sc).mean()
            if stealth > 0:
                sc_c = (z[cand[0]] * z[cand[1]]).sum(1)
                loss = loss + stealth * (mask * torch.nn.functional.softplus(logit_cut + margin - sc_c)).sum() / B
            return loss, torch.sigmoid(sc)

        best_m, best_loss = None, float('inf')
        for rs in range(max(1, RESTARTS)):
            if rs == 0:
                m = torch.zeros(cand.size(1), device=device)
            else:
                u = torch.rand(cand.size(1), generator=g).to(device)
                m = (u * (float(B) / u.sum())).clamp(max=1.0)
            for k in range(steps):
                m.requires_grad_(True)
                loss, _ = loss_of(m)
                gr, = torch.autograd.grad(loss, m)
                with torch.no_grad():
                    m = project_budget(m - lr * gr / (gr.abs().max() + 1e-12), B)
            with torch.no_grad():
                mc = m.cpu()
                trials = [torch.zeros_like(mc).scatter_(0, torch.topk(mc, min(int(B), mc.numel())).indices, 1.0)]
                for _ in range(samples):
                    bern = torch.bernoulli(mc, generator=g)
                    if bern.sum() > B:
                        keep = torch.topk(mc * bern, int(B)).indices
                        bern = torch.zeros_like(mc).scatter_(0, keep, 1.0)
                    trials.append(bern)
                for bm in trials:
                    l, _ = loss_of(bm.to(device))
                    if l.item() < best_loss:
                        best_loss, best_m = l.item(), bm
        with torch.no_grad():
            sel = best_m.bool()
            chosen = cand[:, sel.to(device)].cpu()
            _, p_clean = loss_of(torch.zeros_like(m))
            _, p_adv = loss_of(best_m.to(device))
            if RH.CFG.get('recompute_ew'):
                ew_fin, w_fin = recomputed_weights(cnt_t, int(best_m.sum().item()), RH.CFG['inject_cnt'])
                _, h = step(ei_all, torch.cat([ew_fin.to(device), float(w_fin) * best_m.to(device)]), tr_all, h)
            else:
                _, h = step(ei_all, torch.cat([ew, inj_ew * best_m.to(device)]), tr_all, h)
        plan[t] = chosen.numpy()
        if causal:
            seen.update(set(keys_t) | set((chosen[0] * n + chosen[1]).tolist()))
        prior |= set(mal.flatten().tolist())
        log.append({'t': t, 'n_mal': int(mal.size(1)), 'n_inj': int(sel.sum()),
                    'p_clean': float(p_clean.mean()), 'p_adv': float(p_adv.mean())})
    return plan, log


A.attack = attack
if __name__ == "__main__":
    A.main()
