'''
Trust-mass sweep (2026-12-15): embedding shift at the endpoints of injected covering edges, per aggregator.

For each trained model (aggregator) and each saved attack plan the detector is run over the clean test graph and over the
plan-injected graph (same frozen probation trust). For every injected edge (u, v) of window t the final node embeddings
(GRU output z_t, the input of the decoder) are compared at its endpoints:
    shift(t, w) = ||z_att[t][w] - z_clean[t][w]|| / median_w' ||z_clean[t][w']||,     w in {u, v}
We also report rho, the trust mass the injected edges hold at their destination node,
    rho(v) = sum_{injected e -> v} ew_e * trust_e / sum_{all e -> v} ew_e * trust_e   (self loop of weight 1 included),
and the matched-FPR (1% of the non-injected benign edges of the same run) evasion rate SR of the malicious edges.

    python Euler/rona_shift_sweep.py [--models gmedn gcn ...] [--out Exps/rona/shift_sweep.json]
'''
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rona_run as R
import rona_run_b  # noqa: F401  (patches get_args, registers softmed / guardn aggregators)
import spinup
from loaders import rona_hooks as RH
from loaders.tdata import TData
from models.euler_detector import DetectorEncoder

TAGS = {'gcn': 'F_entente_gcn_s0', 'mean': 'E4_entente_mean_s0', 'guardn': 'F_entente_guardn_s0',
        'softmed': 'F_entente_softmed_s0', 'gmedn': 'F_entente_gmedn_s0'}
G = 'F_entente_gmedn_s0'
# (name, directory holding the plan, file, budget, fam_count or None (= novel cover), cap)
COVER = [(1, 1, 30), (1, 3, 10), (1, 9, 30), (1, 29, 30), (10, 1, 30), (10, 9, 30), (10, 29, 30)]


def cover_plans(G=G, budgets=None):
    out = []
    for b, k, cap in COVER:
        if budgets and b not in budgets:
            continue
        f = 'plan_b%d_ptfrozen_famk%d_famcov_pb24_c%d_k%d_t0.1_c%d.pt' % (b, k, cap, k, cap)
        out.append(('cover_k%d' % k, os.path.join(R.OUT_ROOT, G, f), b, k, cap))
    return out


def run_graph(model, h0_train, times, s, loader, device, plan, cap, fam):
    RH.CFG.update(trust=True, trust_mode='frozen', tau0=0.1, cap=cap)
    RH.CFG['inject_familiar'] = fam is not None
    RH.CFG['fam_count'] = fam
    model.eval()
    RH.CFG['inject']['val'] = {}
    h0, _ = spinup.get_cutoff(model, h0_train, times, {'val_nratio': 1}, s.fpweight, False, device, 'All', s.mc)
    RH.CFG['inject']['test'] = plan or {}
    DetectorEncoder.load_new_data(model.gcns, loader, R.data_kwargs(times, 'test', 'All', s.mc))
    RH.CFG['inject']['test'] = {}
    data = model.gcns.module.data
    with torch.no_grad():
        zs = model.forward(TData.TEST, h0=h0.to(device), no_grad=True)
        p = np.concatenate([model.gcns.decode(data.eis[t].to(device), zs[t], True).cpu().numpy() for t in range(data.T)])
        z = [zt.detach().cpu() for zt in zs]
    y = np.concatenate([(data.ys[t] > 0).numpy() for t in range(data.T)])
    inj = np.concatenate([data.injected[t].numpy() for t in range(data.T)])
    meta = [(data.eis[t].cpu(), data.ews[t].cpu(), data.trust[t].cpu(), data.injected[t].cpu(), data.ys[t].cpu() > 0) for t in range(data.T)]
    return {'z': z, 'p': p, 'y': y, 'inj': inj, 'meta': meta, 'T': data.T, 'n': data.num_nodes}


def sr_matched(p, y, inj, f=0.01):
    m = ~inj
    cut = np.quantile(p[m][~y[m]], f)
    return 100 * float((p[m][y[m]] > cut).mean())          # low score = anomalous; above the cutoff = missed


def shift_stats(clean, att):
    sh_all, sh_dst, rho_node, rho_edge, n_inj, sh_mal, sh_mal_d, rho_mal = [], [], [], [], 0, [], [], []
    for t in range(att['T']):
        ei, ew, tr, inj, ym = att['meta'][t]
        if inj.sum() == 0:
            continue
        zc, za = clean['z'][t], att['z'][t]
        nrm = zc.norm(dim=1)
        med = nrm.median()
        if med <= 0:
            med = nrm[nrm > 0].median()
        d = (za - zc).norm(dim=1) / med
        u, v = ei[0][inj], ei[1][inj]
        sh_all += d[torch.cat([u, v]).unique()].tolist()
        dv = v.unique()
        sh_dst += d[dv].tolist()
        a = ew * tr
        n = att['n']
        tot = torch.ones(n).index_add_(0, ei[1], a)           # + self loop (weight 1)
        injm = torch.zeros(n).index_add_(0, ei[1][inj], a[inj])
        rho_node += (injm[dv] / tot[dv]).tolist()
        rho_edge += tr[inj].tolist()
        # shift where it matters: the endpoints of the malicious (red-team) edges of the same window
        mm = ym & ~inj
        if mm.any():
            mu, mv = ei[0][mm], ei[1][mm]
            sh_mal += d[torch.cat([mu, mv]).unique()].tolist()
            mvu = mv.unique()
            sh_mal_d += d[mvu].tolist()
            rho_mal += (injm[mvu] / tot[mvu]).tolist()
        n_inj += int(inj.sum())
    f = lambda x, q=None: float(np.mean(x)) if q is None else float(np.quantile(x, q))
    return {'n_inj': n_inj, 'n_nodes': len(sh_dst), 'shift_mean': f(sh_all), 'shift_med': f(sh_all, .5), 'shift_p90': f(sh_all, .9),
            'shift_dst_mean': f(sh_dst), 'shift_dst_med': f(sh_dst, .5), 'rho_trust': f(rho_edge), 'rho_mass': f(rho_node),
            'mal_shift_mean': f(sh_mal), 'mal_shift_dst_mean': f(sh_mal_d), 'mal_shift_dst_med': f(sh_mal_d, .5), 'mal_rho_mass': f(rho_mal)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=['gmedn', 'gcn', 'mean', 'softmed', 'guardn'])
    ap.add_argument('--out', default=os.path.join(R.OUT_ROOT, 'shift_sweep.json'))
    ap.add_argument('--seed', type=int, default=0)   # seed s: tags ..._s<seed>; results keyed by model as before
    ap.add_argument('--budgets', type=int, nargs='+', default=None)
    c = ap.parse_args()
    R.set_seed(c.seed)
    global G
    G = 'F_entente_gmedn_s%d' % c.seed
    torch.backends.cudnn.enabled = False
    device = torch.device('cuda')
    from rona_attack import load_model
    res = json.load(open(c.out)) if os.path.exists(c.out) else {}
    for name in c.models:
        tag = TAGS[name].replace('_s0', '_s%d' % c.seed)
        a, s, times, loader, model, h0 = load_model(tag, device)
        clean, rows = {}, res.setdefault(name, {})
        plans = list(cover_plans(G, c.budgets))
        for b, f in ((1, 'plan_b1_ptfrozen.pt'), (10, 'plan_b10_ptfrozen.pt')):
            if c.budgets and b not in c.budgets:
                continue
            own = os.path.join(R.OUT_ROOT, tag, f)
            if os.path.exists(own):
                plans.append(('novel_own', own, b, None, 30))
            else:                    # no plan crafted against this model: transfer the GMed-T one (novel cover)
                plans.append(('novel_gmedn', os.path.join(R.OUT_ROOT, G, f), b, None, 30))
        for kind, path, b, k, cap in plans:
            key = '%s_b%d' % (kind, b)
            if key in rows:
                continue
            if not os.path.exists(path):
                print('MISSING', path, flush=True)
                continue
            if cap not in clean:
                clean[cap] = run_graph(model, h0, times, s, loader, device, None, cap, None)
            att = run_graph(model, h0, times, s, loader, device, torch.load(path, map_location='cpu'), cap, k)
            r = shift_stats(clean[cap], att)
            r.update(budget=b, fam_count=k, cap=cap, kind=kind, plan=os.path.basename(path),
                     sr_clean=sr_matched(clean[cap]['p'], clean[cap]['y'], clean[cap]['inj']),
                     sr_att=sr_matched(att['p'], att['y'], att['inj']))
            rows[key] = r
            print('ROW', name, key, json.dumps(r), flush=True)
            del att
            json.dump(res, open(c.out, 'w'), indent=1)
        del clean, model
        torch.cuda.empty_cache()
    json.dump(res, open(c.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
