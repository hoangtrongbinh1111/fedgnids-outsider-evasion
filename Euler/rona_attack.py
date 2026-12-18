'''
Outsider edge-injection evasion attack against a trained (federated) Euler GNIDS.

Threat model: the attacker controls compromised hosts (sources of malicious edges and
the attacker infrastructure they talk to) but no FL client and no log pipeline. At test
snapshot t it may create up to  b * |M_t|  extra connections *originating* from hosts it
controls (C_t = endpoints of malicious edges seen up to t), to raise the decoder score
of its malicious edges M_t above the detection cutoff.

White-box, adaptive: the attacker knows the weights, the aggregator and the temporal
trust of every candidate edge. Optimization = PGD on a continuous edge mask with a
budget projection (Xu et al., IJCAI'19), followed by random-sampling discretization.
The GRU state is propagated sequentially through the perturbed snapshots, and the final
plan is re-scored by the unmodified evaluation pipeline (rona_run.evaluate).

    python Euler/rona_attack.py --tag E0_entente_gcn_s0 --budgets 1 2 5 10
'''
import argparse
import json
import os
import sys
import time
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rona_run as R
import spinup
from loaders import rona_hooks as RH
from models.embedders import detector_rgcn_rref
from models.euler_detector import DetectorEncoder, DetectorRecurrent
from models.recurrent import GRU
from models.robust_conv import temporal_trust


def load_model(tag, device):
    ck = torch.load(os.path.join(R.OUT_ROOT, tag, 'ckpt.pt'), map_location='cpu')
    a = R.get_args(['--tag', tag] + sum([['--' + k, str(v)] for k, v in ck['args'].items()
                                         if k not in ('tag', 'train_inject') and v is not None], []))
    s, times, loader, _ = R.build_env(a)
    # history counters for trust are built when train/val data are loaded; a model trained
    # on poisoned data (--train_inject, e.g. trust farming) must see the same history
    if ck['args'].get('train_inject'):
        RH.CFG['inject']['train'] = torch.load(ck['args']['train_inject'])
    loader(**R.data_kwargs(times, 'train', 'All', s.mc))
    RH.CFG['inject']['train'] = {}
    rrefs = detector_rgcn_rref(loader, R.data_kwargs(times, 'val', 'All', s.mc, device), a.hidden, a.hidden)
    model = DetectorRecurrent(GRU(a.hidden, a.hidden, a.zdim), rrefs, device).to(device)
    model.load_state_dict(ck['state'])
    model.eval()
    return a, s, times, loader, model, ck['h0'].to(device)


class Stepper:
    '''One-snapshot forward of the encoder + one GRU step, differentiable in edge weights.'''

    def __init__(self, model, device):
        self.enc = model.gcns.module
        self.rnn = model.rnn
        self.x = self.enc.data.xs.to(device)

    def __call__(self, ei, ew, trust, h):
        if hasattr(self.enc, 'step'):      # RArgus (--arch argus)
            g = self.enc.step(self.x, ei, ew, trust)
        else:
            g = self.enc.relu(self.enc.c1(self.x, ei, ew, trust))
            g = self.enc.relu(self.enc.c2(g, ei, ew, trust))
        out, h = self.rnn.rnn(g.unsqueeze(0), h)
        return self.rnn.lin(out)[0], h


def recomputed_weights(cnt, k, inject_cnt):
    '''Standardized weights (loaders.load_utils.std_edge_w) of a window whose raw event counts are
    cnt after k injected edges with inject_cnt events each: (existing edge weights, injected weight).'''
    full = torch.cat([cnt, torch.full((k,), float(inject_cnt))])
    sd = full.std()
    w = torch.sigmoid(torch.floor(full / sd))
    w = torch.where(torch.isfinite(full / sd), w, torch.zeros_like(w))
    return w[:cnt.numel()], (w[cnt.numel()] if k > 0 else torch.sigmoid(torch.floor(torch.tensor(float(inject_cnt)) / sd)))


def project_budget(m, B):
    '''Euclidean projection onto {0 <= m <= 1, sum(m) <= B} by bisection on the shift.'''
    c = m.clamp(0, 1)
    if c.sum() <= B:
        return c
    lo, hi = (m.min() - 1).item(), m.max().item()
    for _ in range(40):
        mu = (lo + hi) / 2
        if (m - mu).clamp(0, 1).sum() > B:
            lo = mu
        else:
            hi = mu
    return (m - hi).clamp(0, 1)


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

        m = torch.zeros(cand.size(1), device=device)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--budgets', type=int, nargs='+', default=[1, 2, 5, 10])
    ap.add_argument('--steps', type=int, default=60)
    ap.add_argument('--transfer_from', default=None, help='reuse plans crafted on another model')
    ap.add_argument('--stealth', type=float, default=0.0, help='weight of the "injected edges stay unflagged" term')
    ap.add_argument('--margin', type=float, default=1.0, help='logit margin above the cutoff required of injected edges')
    ap.add_argument('--inject_ew', type=float, default=None,
                    help='standardized weight of injected edges (default: rona_hooks 0.5; 1.0 = max observed)')
    ap.add_argument('--plugin_trust', default=None, choices=['frozen', 'causal'],
                    help='evaluate (and attack) with test-time temporal trust on a model trained without it')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--cpu', type=int, default=0)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--samples', type=int, default=20, help='Bernoulli discretization samples')
    ap.add_argument('--familiar', type=int, default=0,
                    help='1: every malicious test pair counts as seen >= cap times in train+val '
                         '(idealized familiar-path attacker; model weights unchanged)')
    ap.add_argument('--learned_trust', default=None,
                    help='path of a LearnedTrust checkpoint (replaces tau0/kappa_cap); needs --plugin_trust frozen')
    ap.add_argument('--fam_count', type=int, default=0,
                    help='with --familiar_cover: covering pairs count as seen this many times (default: = trust cap)')
    ap.add_argument('--cand_seen', type=int, default=0,
                    help='realistic familiar attacker: covering edges only along host pairs seen >= this many '
                         'times in train+val history (0 = off)')
    ap.add_argument('--familiar_cover', type=int, default=0,
                    help='1: every covering edge counts as seen >= cap times (full trust); idealized '
                         'attacker with footholds that routinely talk to the targets')
    ap.add_argument('--suffix', default='', help='extra suffix for plan/json file names')
    ap.add_argument('--loss', default='bce', choices=['bce', 'cw'],
                    help="attacker objective: 'bce' = mean -log p (default), 'cw' = margin loss")
    ap.add_argument('--kappa', type=float, default=0.5, help='logit margin above the cutoff for --loss cw')
    ap.add_argument('--cand', default='all', choices=['all', 'endpoints', 'pool'],
                    help='candidate destinations of covering edges: any host (default), the endpoints of the '
                         'malicious edges of the window, or those endpoints and their in-neighbours')
    ap.add_argument('--control', default='src', choices=['src', 'both', 'reached'],
                    help="hosts that may originate covering edges: sources of malicious edges so far (default), "
                         "both endpoints (including the current window's destinations), or 'reached': current "
                         "sources plus both endpoints of the malicious edges of earlier windows")
    ap.add_argument('--ctrl_silo', default=None,
                    help='covering edges originate only from --ctrl_n compromised hosts of this silo')
    ap.add_argument('--ctrl_n', type=int, default=0)
    ap.add_argument('--ctrl_pick', default='random', choices=['random', 'low', 'mid', 'high'])
    ap.add_argument('--ctrl_reach', type=int, default=0)
    ap.add_argument('--protect_top', type=int, default=0, help='no covering edge into the K hosts of largest in-degree')
    ap.add_argument('--protect_mal', type=int, default=0, help='no covering edge into any endpoint of a malicious edge')
    ap.add_argument('--seg_groups', type=int, default=0,
                    help='block segmentation: hosts fall into this many groups, same-group pairs are reachable, other pairs with probability --seg_cross')
    ap.add_argument('--seg_cross', type=float, default=0.0)
    ap.add_argument('--reach_frac', type=float, default=1.0,
                    help='network segmentation: each (source, destination) pair is reachable with this probability (fixed pseudo-random mask)')
    ap.add_argument('--synth', default=None,
                    help='semi-synthetic test set: torch file {"edges": {t: 2 x m}, "ew": w, "remove_real": bool}')
    ap.add_argument('--recompute_ew', type=int, default=0,
                    help='1: recompute the standardized edge weights of each window from raw event counts after '
                         'injection (covering edges carry --inject_cnt events) instead of a fixed --inject_ew')
    ap.add_argument('--inject_cnt', type=int, default=1, help='events per covering edge with --recompute_ew')
    ap.add_argument('--boost', type=int, default=0,
                    help='1: instead of new covering edges, raise the event weight of up to b*|M_t| connections '
                         'that the controlled hosts already make in the window (malicious ones included) to '
                         '--boost_w; these keep their own trust, so familiar ones are fully trusted')
    ap.add_argument('--boost_w', type=float, default=1.0, help='weight of a boosted connection (1.0 = max observed)')
    ap.add_argument('--random', type=int, default=0,
                    help='1: model-free baseline, covering edges drawn uniformly from the candidate set (--cand)')
    ap.add_argument('--share_hist', type=int, default=0,
                    help="1: the silos pool their edge-familiarity counts (train+val history), so that trust "
                         "in one silo's view also counts connections seen only by the other silos")
    ap.add_argument('--client', default='All',
                    help="'All' = global-graph inference; a silo id = attack and evaluate that silo's view "
                         "(its subgraph plus one-hop cross-silo edges, its own cutoff and trust history)")
    c = ap.parse_args()
    R.set_seed(c.seed)
    # cuDNN refuses GRU backward in eval mode; the native kernel computes the same function
    torch.backends.cudnn.enabled = False
    device = torch.device('cpu') if c.cpu else torch.device('cuda')
    if c.cpu:
        torch.set_num_threads(c.threads)
    a, s, times, loader, model, h0 = load_model(c.tag, device)
    if c.plugin_trust:
        RH.CFG.update(trust=True, trust_mode=c.plugin_trust)
    if c.learned_trust:
        from learned_trust import install
        install(c.learned_trust)
        suf_lt = '_lt' + os.path.splitext(os.path.basename(c.learned_trust))[0]
    if c.inject_ew is not None:
        RH.CFG['inject_ew'] = c.inject_ew
    if c.recompute_ew:
        RH.CFG.update(recompute_ew=True, inject_cnt=c.inject_cnt)
    if c.synth:
        RH.CFG['synth'] = torch.load(c.synth)
        c.suffix = '_synth' + os.path.splitext(os.path.basename(c.synth))[0].replace('lanl_synth_', '') + c.suffix
    if c.familiar:
        from rona_replay import familiarize
        print('familiarized %d malicious pairs' % len(familiarize(times, s, loader, max(RH.CFG['cap'], 1))),
              flush=True)
    if c.client != 'All':
        RH.CFG['inject']['train'] = {}
        for ph in ('train', 'val'):                      # builds this silo's trust history
            loader(**R.data_kwargs(times, ph, c.client, s.mc))
    if c.share_hist and c.client != 'All':
        others = sorted({str(v) for v in s.mc.values()} - {str(c.client)})
        pooled = Counter()
        for k in others:
            for ph in ('train', 'val'):
                loader(**R.data_kwargs(times, ph, k, s.mc))
            pooled.update(RH.HISTORY[k]['train'])
            pooled.update(RH.HISTORY[k]['val'])
        RH.EXTRA_TEST_COUNTS.update(pooled)
        print('shared familiarity from silos %s: %d pairs' % (others, len(pooled)), flush=True)
    hist = RH.HISTORY[c.client]
    base_counts = hist['train'] + hist['val'] + RH.EXTRA_TEST_COUNTS
    out_dir = os.path.join(R.OUT_ROOT, c.tag)
    results = {}
    clean = R.evaluate(model, h0, times, s, loader, device, client=c.client)
    results['clean'] = clean
    print('CLEAN', json.dumps(clean), flush=True)
    suf = '_s%g' % c.stealth if c.stealth > 0 else ''
    if c.plugin_trust:
        suf = '_pt' + c.plugin_trust + suf
    if c.learned_trust:
        suf = suf_lt + suf
    if c.inject_ew is not None:
        suf += '_ew%g' % c.inject_ew
    if c.stealth > 0 and c.margin != 1.0:
        suf += '_m%g' % c.margin
    if c.familiar:
        suf += '_fam'
    if c.ctrl_reach and c.ctrl_silo is None:
        suf += '_reach'
    if c.protect_top > 0:
        suf += '_ptop%d' % c.protect_top
    if c.protect_mal:
        suf += '_pmal'
    if c.seg_groups > 0:
        suf += '_seg%d_x%g' % (c.seg_groups, c.seg_cross)
    if c.reach_frac < 1.0:
        suf += '_rf%g' % c.reach_frac
    if (c.reach_frac < 1.0 or c.seg_groups > 0) and c.seed:
        suf += '_ms%d' % c.seed
    if c.ctrl_silo is not None:
        suf += '_cs%s_n%d' % (c.ctrl_silo, c.ctrl_n) + ('' if c.ctrl_pick == 'random' else '_' + c.ctrl_pick) + ('_reach' if c.ctrl_reach else '')
    if c.cand_seen:
        RH.CFG['cand_seen'] = c.cand_seen
        suf += '_seen%d' % c.cand_seen
    if c.fam_count:
        # pre-positioning depth (2026-12-10): every covering pair counts as seen fam_count times,
        # instead of full trust (== defense cap). Needs --familiar_cover 1.
        RH.CFG['fam_count'] = c.fam_count
        suf += '_famk%d' % c.fam_count
    if c.familiar_cover:
        RH.CFG['inject_familiar'] = True
        suf += '_famcov'
    if c.client != 'All':
        suf += '_c' + c.client
    if c.loss == 'cw':
        suf += '_cw%g' % c.kappa
    if c.control != 'src':
        suf += '_ctl' + c.control
    if c.cand != 'all':
        suf += '_cand' + c.cand
    if c.recompute_ew:
        suf += '_rw' + ('' if c.inject_cnt == 1 else str(c.inject_cnt))
    if c.boost:
        assert not (c.recompute_ew or c.familiar_cover or c.stealth > 0 or c.transfer_from), \
            '--boost is evaluated with appended weights only'
        RH.CFG['boost_w'] = c.boost_w
        suf += '_boost' + ('' if c.boost_w == 1.0 else '%g' % c.boost_w)
    if c.random:
        assert not (c.boost or c.recompute_ew or c.transfer_from), '--random uses appended weights only'
        suf += '_rand'
    if c.share_hist:
        suf += '_sh'
    suf += c.suffix
    for b in c.budgets:
        t0 = time.time()
        if c.transfer_from:
            plan = torch.load(os.path.join(R.OUT_ROOT, c.transfer_from, 'plan_b%d%s.pt' % (b, suf)))
            log = None
        else:
            # cutoff + val hidden state, exactly as in evaluation
            hval, _ = spinup.get_cutoff(model, h0, times, {'val_nratio': 1}, s.fpweight, False, device,
                                        c.client, s.mc)
            plan, log = attack(model, hval, times, s, loader, device, b, steps=c.steps, seed=c.seed,
                               samples=c.samples, base_counts=base_counts, stealth=c.stealth,
                               cutoff=float(model.cutoff), margin=c.margin, client=c.client,
                               loss_type=c.loss, kappa=c.kappa, control=c.control, ctrl_silo=c.ctrl_silo, ctrl_n=c.ctrl_n, ctrl_pick=c.ctrl_pick, ctrl_reach=c.ctrl_reach, reach_frac=c.reach_frac, seg_groups=c.seg_groups, seg_cross=c.seg_cross, protect_top=c.protect_top, protect_mal=c.protect_mal,
                               cand_mode=c.cand, boost=bool(c.boost), boost_w=c.boost_w,
                               model_free=bool(c.random))
            torch.save(plan, os.path.join(out_dir, 'plan_b%d%s.pt' % (b, suf)))
        if c.boost:
            RH.CFG['boost'] = plan
            res = R.evaluate(model, h0, times, s, loader, device, client=c.client)
            RH.CFG['boost'] = {}
            if log:
                res['n_mal_boosted_plan'] = int(sum(l.get('n_mal_boosted', 0) for l in log))
        else:
            res = R.evaluate(model, h0, times, s, loader, device, test_inject=plan, client=c.client)
        res['budget'] = b
        res['stealth'] = c.stealth
        res['margin'] = c.margin
        res['attack_time'] = time.time() - t0
        if log:
            res['pred_p_adv'] = float(np.nanmean([l['p_adv'] for l in log]))
            res['pred_p_clean'] = float(np.nanmean([l['p_clean'] for l in log]))
        results['b%d' % b] = res
        print('ATTACK', json.dumps(res), flush=True)
    name = ('attack_transfer_%s%s.json' % (c.transfer_from, suf) if c.transfer_from
            else 'attack%s.json' % suf)
    json.dump(results, open(os.path.join(out_dir, name), 'w'), indent=1)


if __name__ == '__main__':
    main()
