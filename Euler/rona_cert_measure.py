'''
Empirical measurements for a certified-robustness analysis of GMed-T with probation trust (2026-12-15).

For a saved attack plan the detector is run on the clean test graph and on the attacked test graph (same model, same
trust, same history) and, per (window, node), the script records
  (a) rho: injected share of the aggregation mass at each GNN layer (rho_a: raw trust-weighted weight a = ew*trust incl.
      self loop; rho_n: GCN-normalised weight n_ij that the geometric median actually uses), at destination and source
      of every injected edge;
  (b) shift of the aggregated message ||out_att-out_clean|| and of the location ||loc_att-loc_clean|| per layer, of the
      layer-2 output g and of the final embedding z (after the GRU), vs the benign radius R (max / weighted-mean
      distance of the benign in-neighbour messages to the clean location);
  (c) decoder sensitivity: gradient norm of the edge score p = sigmoid(z_u . z_v) w.r.t. (z_u, z_v) over benign edges;
  (d) per malicious edge: clean margin to the cutoff (matched FPR), score shift, and what fraction a bound of the form
      Lip * shift_bound < margin would certify (several variants of Lip and shift bound).

    python Euler/rona_cert_measure.py --tag F_entente_gmedn_s0 --plans b1=<plan.pt> b10=<plan.pt>
(run from the ENTENTE directory; ENT_BUCKET=24 for probation trust)
'''
import argparse
import json
import os
import sys

import numpy as np
import torch
from torch_scatter import scatter_add, scatter_max
from torch_geometric.utils import add_remaining_self_loops

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rona_run as R
import spinup
from loaders import rona_hooks as RH
from loaders.tdata import TData
from models.euler_detector import DetectorEncoder


def agg_info(conv, h, ei, ew, tr, inj):
    '''replicates RobustConv.aggregate (gmedn) and returns the intermediate quantities per node'''
    n = h.size(0)
    a = ew * tr
    ei2, a2 = add_remaining_self_loops(ei, a, fill_value=1.0, num_nodes=n)
    src, dst = ei2
    deg = scatter_add(a2, dst, dim=0, dim_size=n)
    dinv = deg.pow(-0.5)
    dinv[torch.isinf(dinv)] = 0
    norm = dinv[src] * a2 * dinv[dst]
    mass = scatter_add(norm, dst, dim=0, dim_size=n)
    loc = conv._irls(h, src, dst, norm, n)
    out = mass.unsqueeze(1) * loc + conv.bias
    s0, d0 = ei
    inj_a = scatter_add(a * inj.float(), d0, dim=0, dim_size=n)
    inj_n = scatter_add(dinv[s0] * a * dinv[d0] * inj.float(), d0, dim=0, dim_size=n)
    dist = (h[src] - loc[dst]).norm(dim=1)
    rmax = scatter_max(dist, dst, dim=0, dim_size=n)[0]
    rmean = scatter_add(norm * dist, dst, dim=0, dim_size=n) / (mass + 1e-12)
    return {'out': out, 'loc': loc, 'mass': mass, 'deg': deg, 'rho_a': inj_a / (deg + 1e-12),
            'rho_n': inj_n / (mass + 1e-12), 'rmax': rmax, 'rmean': rmean, 'h': h}


@torch.no_grad()
def forward_all(model, h0, times, s, loader, device, plan):
    '''loads clean (plan None) or attacked test graph; returns layer internals, z, scores, labels'''
    RH.CFG['inject']['val'] = {}
    RH.CFG['inject']['test'] = plan or {}
    DetectorEncoder.load_new_data(model.gcns, loader, R.data_kwargs(times, 'test', 'All', s.mc))
    RH.CFG['inject']['test'] = {}
    enc = model.gcns.module
    enc._batch_cache = {}                     # the embedder caches the batched graph per data object
    data = enc.data
    T, n = data.T, data.num_nodes
    ei, ew, tr = enc._batched(TData.TEST)
    inj = torch.cat([data.injected[t] for t in range(T)]).to(device)
    assert inj.numel() == ei.size(1)
    h1 = enc.c1.lin(data.xs.to(device)).repeat(T, 1)
    i1 = agg_info(enc.c1, h1, ei, ew, tr, inj)
    x = enc.relu(i1['out'])
    h2 = enc.c2.lin(x)
    i2 = agg_info(enc.c2, h2, ei, ew, tr, inj)
    g = enc.relu(i2['out'])
    zs = model.forward(TData.TEST, h0=h0.to(device), no_grad=True)
    p = torch.cat([model.gcns.decode(data.eis[t].to(device), zs[t], True) for t in range(T)])
    y = np.concatenate([(data.ys[t] > 0).numpy() for t in range(T)])
    injn = inj.cpu().numpy()
    tt = np.concatenate([np.full(data.eis[t].size(1), t) for t in range(T)])
    eis = torch.cat([data.eis[t] for t in range(T)], 1)
    ew_e = torch.cat([data.ews[t] for t in range(T)])
    tr_e = torch.cat([data.trust[t] for t in range(T)])
    return dict(i1=i1, i2=i2, g=g, z=zs.detach(), p=p, y=y, inj=injn, t=tt, ei=eis, ew=ew_e, tr=tr_e, T=T, n=n,
                cutoff=float(model.cutoff))


def q(x, qs=(0.5, 0.9, 0.99, 1.0)):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {'n': 0}
    d = {'n': int(x.size), 'mean': float(x.mean())}
    for k in qs:
        d['p%g' % (100 * k) if k < 1 else 'max'] = float(np.quantile(x, k))
    return d


def device_of(A):
    return A['ei'].device


def minsker_c(rho):
    rho = np.asarray(rho, dtype=float)
    out = np.full(rho.shape, np.inf)
    ok = rho < 0.5
    out[ok] = (1 - rho[ok]) / np.sqrt(1 - 2 * rho[ok])
    return out


def measure(C, A, fpr=0.01):
    T, n = C['T'], C['n']
    ec = int((~A['inj']).sum())
    # the attacked edge list is the clean one plus appended injected edges, per window
    ref = A['ei'][:, torch.from_numpy(~A['inj']).to(A['ei'].device)]
    assert ref.shape == C['ei'].shape and bool((ref == C['ei']).all()), 'edge order mismatch'
    ym = C['y']                                       # clean labels
    pc = C['p'].cpu().numpy()
    pa_all = A['p'].cpu().numpy()
    pa = pa_all[~A['inj']]
    ben = ~ym
    cut_c = float(np.quantile(pc[ben], fpr))          # defender cutoff at matched FPR, clean benign
    cut_a = float(np.quantile(pa[ben], fpr))          # attacked read-out (as SR_m in rona_run)
    mal = np.where(ym)[0]
    res = {'n_edges': ec, 'n_mal': int(ym.sum()), 'n_inj': int(A['inj'].sum()), 'cutoff_clean': cut_c,
           'cutoff_att': cut_a, 'SR_clean_m': float((pc[mal] > cut_c).mean()), 'SR_att_m': float((pa[mal] > cut_a).mean()),
           'SR_att_fixedcut': float((pa[mal] > cut_c).mean()), 'cutoff_model': C['cutoff']}

    # node-level quantities, index = t*n + v
    ci1, ci2, ai1, ai2 = C['i1'], C['i2'], A['i1'], A['i2']
    nn = lambda x: x.norm(dim=1).cpu().numpy()
    d_loc1, d_out1 = nn(ai1['loc'] - ci1['loc']), nn(ai1['out'] - ci1['out'])
    d_loc2, d_out2 = nn(ai2['loc'] - ci2['loc']), nn(ai2['out'] - ci2['out'])
    d_g, d_z = nn(A['g'] - C['g']), nn(A['z'].reshape(T * n, -1) - C['z'].reshape(T * n, -1))
    zc = C['z'].reshape(T * n, -1)
    nd = {'rho_a1': ai1['rho_a'], 'rho_n1': ai1['rho_n'], 'rho_a2': ai2['rho_a'], 'rho_n2': ai2['rho_n']}
    nd = {k: v.cpu().numpy() for k, v in nd.items()}
    R1m, R1a = ci1['rmax'].cpu().numpy(), ci1['rmean'].cpu().numpy()
    R2m, R2a = ci2['rmax'].cpu().numpy(), ci2['rmean'].cpu().numpy()
    norm_loc2 = nn(ci2['loc'])
    mass_c2, mass_a2 = ci2['mass'].cpu().numpy(), ai2['mass'].cpu().numpy()
    d_mass2 = np.abs(mass_a2 - mass_c2)

    # influence flags (rigorous zero-shift certificate): node-window (t,x) is shifted now if the injected mass at x is > 0
    # at layer 2, or an in-neighbour w of x (self loop included) has injected mass > 0 at layer 1 (its layer-1 output
    # feeds x's layer 2); the per-node GRU carries any shift to all later windows (cumulative flag)
    ei_b = A['ei'].cpu().numpy()
    NT = T * n
    bt = A['t']
    gsrc = torch.from_numpy(bt * n + ei_b[0]).to(device_of(A)); gdst = torch.from_numpy(bt * n + ei_b[1]).to(device_of(A))
    r1pos = torch.from_numpy(nd['rho_n1'] > 0).to(device_of(A)).float()
    nb_any = torch.zeros(NT, device=device_of(A)).scatter_reduce(0, gdst, r1pos[gsrc], 'amax', include_self=True).cpu().numpy() > 0
    own1 = nd['rho_n1'] > 0
    shift_now = (nd['rho_n2'] > 0) | nb_any | own1
    nbr_only = nb_any & ~(nd['rho_n2'] > 0)             # shifted only through a neighbour's layer-1 change (bound not applicable)
    cum = np.cumsum(shift_now.reshape(T, n), axis=0).reshape(-1) > 0
    cum_prev = np.concatenate([np.zeros((1, n), bool), np.cumsum(shift_now.reshape(T, n), axis=0)[:-1] > 0], 0).reshape(-1)
    # injected edges: endpoints
    inj_idx = np.where(A['inj'])[0]
    ie = A['ei'][:, torch.from_numpy(A['inj']).to(A['ei'].device)].cpu().numpy()
    it = A['t'][inj_idx]
    dst_nodes = np.unique(it * n + ie[1])
    src_nodes = np.unique(it * n + ie[0])
    tab = {}
    for nm, nodes in (('dst', dst_nodes), ('src', src_nodes)):
        tab[nm] = {'n_nodes': int(len(nodes))}
        for k in ('rho_a1', 'rho_n1', 'rho_a2', 'rho_n2'):
            tab[nm][k] = q(nd[k][nodes])
        tab[nm].update({'d_loc1': q(d_loc1[nodes]), 'd_out1': q(d_out1[nodes]), 'R1_max': q(R1m[nodes]),
                        'R1_mean': q(R1a[nodes]), 'd_loc2': q(d_loc2[nodes]), 'd_out2': q(d_out2[nodes]),
                        'R2_max': q(R2m[nodes]), 'R2_mean': q(R2a[nodes]), 'd_g': q(d_g[nodes]), 'd_z': q(d_z[nodes]),
                        'norm_z_clean': q(np.linalg.norm(zc[nodes].cpu().numpy(), axis=1)),
                        'ratio_dloc2_over_R2max': q((d_loc2[nodes] / R2m[nodes])[R2m[nodes] > 1e-6]),
                        'ratio_dloc1_over_R1max': q((d_loc1[nodes] / R1m[nodes])[R1m[nodes] > 1e-6]),
                        'frac_rho_n2_ge_half': float((nd['rho_n2'][nodes] >= 0.5).mean()),
                        'frac_R2_zero': float((R2m[nodes] <= 1e-6).mean())})
    res['attacked_nodes'] = tab

    # (c) decoder sensitivity over benign clean edges: p = sigmoid(z_u . z_v); grad wrt (z_u, z_v) analytic
    ei_c = C['ei'].cpu().numpy()
    zt = lambda tt_, v: tt_ * n + v
    Zc = C['z'].reshape(T * n, -1)
    iu, iv = torch.from_numpy(zt(C['t'], ei_c[0])).to(Zc.device), torch.from_numpy(zt(C['t'], ei_c[1])).to(Zc.device)
    zu, zv = Zc[iu], Zc[iv]
    sc = (zu * zv).sum(1)
    pe = torch.sigmoid(sc)
    gn_logit = torch.sqrt((zu ** 2).sum(1) + (zv ** 2).sum(1))               # ||grad_(zu,zv) of the logit||
    gn_p = (pe * (1 - pe)) * gn_logit
    gn_p_np, gn_l_np = gn_p.cpu().numpy(), gn_logit.cpu().numpy()
    res['decoder'] = {'grad_p_benign': q(gn_p_np[ben]), 'grad_logit_benign': q(gn_l_np[ben]),
                      'grad_p_malicious': q(gn_p_np[ym]), 'norm_z_benign': q(zu.norm(dim=1).cpu().numpy()[ben])}
    L_p99, L_max, L_med = [float(np.quantile(gn_p_np[ben], x)) for x in (0.99, 1.0, 0.5)]
    # global bound: sup of sigmoid' (=1/4) * sup ||(z_u, z_v)|| over all clean embeddings
    zn = Zc.norm(dim=1)
    L_glob = 0.25 * float(np.sqrt(2) * zn.max())
    res['decoder']['L_global_quarter_sqrt2_maxnorm'] = L_glob

    # (d) per malicious edge
    mu, mv, mt = ei_c[0][mal], ei_c[1][mal], C['t'][mal]
    nu, nv = mt * n + mu, mt * n + mv
    marg = cut_c - pc[mal]                              # >0: detected in the clean graph with that slack
    dp = pa[mal] - pc[mal]                              # score shift caused by the attack
    dzu, dzv = d_z[nu], d_z[nv]
    obs = np.sqrt(dzu ** 2 + dzv ** 2)
    L_loc = gn_p_np[mal]
    # radius/rho bound on the shift of the final-layer aggregated message of an endpoint (Minsker-type, see header)
    def msg_bound(nodes, heur):
        rho = nd['rho_n2'][nodes]
        c = minsker_c(rho)
        loc_term = c * R2m[nodes] if not heur else 2 * rho / np.where(rho < 0.5, 1 - 2 * rho, np.nan) * R2m[nodes]
        return mass_a2[nodes] * loc_term + d_mass2[nodes] * norm_loc2[nodes]
    # gain from the layer-2 output to the final embedding (GRU + lin), empirical over attacked nodes
    att_nodes = np.unique(np.concatenate([dst_nodes, src_nodes]))
    gain = d_z[att_nodes] / (d_g[att_nodes] + 1e-12)
    gain_n = d_z[att_nodes][d_g[att_nodes] > 1e-9] / d_g[att_nodes][d_g[att_nodes] > 1e-9]
    G99, Gmax = float(np.quantile(gain_n, 0.99)), float(gain_n.max())
    res['gain_g_to_z'] = q(gain_n)
    b_cons = np.sqrt(msg_bound(nu, False) ** 2 + msg_bound(nv, False) ** 2)
    b_heur = np.sqrt(msg_bound(nu, True) ** 2 + msg_bound(nv, True) ** 2)
    finite = lambda x: np.where(np.isfinite(x), x, np.inf)
    touched_u, touched_v = nd['rho_n2'][nu] > 0, nd['rho_n2'][nv] > 0
    touched1 = (nd['rho_n1'][nu] > 0) | (nd['rho_n1'][nv] > 0)
    res['mal'] = {
        'n': int(len(mal)), 'frac_clean_detected': float((marg > 0).mean()),
        'frac_endpoint_rho2_gt0': float((touched_u | touched_v).mean()),
        'frac_endpoint_rho1_gt0': float(touched1.mean()),
        'rho_n2_max_endpoint': q(np.maximum(nd['rho_n2'][nu], nd['rho_n2'][nv])),
        'rho_n2_max_endpoint_touched': q(np.maximum(nd['rho_n2'][nu], nd['rho_n2'][nv])[touched_u | touched_v]),
        'margin_detected': q(marg[marg > 0]), 'score_shift': q(dp), 'score_shift_abs': q(np.abs(dp)),
        'dz_endpoint_obs': q(obs), 'dz_endpoint_obs_touched': q(obs[touched_u | touched_v]),
        'dz_over_R2max_dst_nodes_only': None}
    det = marg > 0
    trivial = ~cum[nu] & ~cum[nv]
    # a bound that only models the current-window own injected mass is applicable at an endpoint iff no earlier shift and
    # no neighbour-propagated layer-1 shift exists there
    app_u = ~cum_prev[nu]
    app_v = ~cum_prev[nv]
    appl = app_u & app_v
    res['mal']['frac_zero_influence'] = float(trivial.mean())
    res['mal']['frac_bound_applicable'] = float(appl.mean())
    res['mal']['SR_att_zero_influence'] = float((pa[mal][trivial] > cut_a).mean()) if trivial.any() else None
    res['mal']['SR_att_influenced'] = float((pa[mal][~trivial] > cut_a).mean()) if (~trivial).any() else None
    res['mal']['dz_obs_zero_influence_max'] = float(obs[trivial].max()) if trivial.any() else None
    b_cons = np.where(appl, b_cons, np.where(trivial, 0.0, np.inf))
    b_heur = np.where(appl, b_heur, np.where(trivial, 0.0, np.inf))
    cert = {}
    for nm, Ls in (('L_local', L_loc), ('L_p99', L_p99), ('L_max', L_max), ('L_global', L_glob)):
        for bn, bound in (('obs_shift(not a bound)', obs), ('rho_R_heur_G99', G99 * b_heur), ('rho_R_conservative_G99', G99 * b_cons),
                          ('rho_R_conservative_Gmax', Gmax * b_cons)):
            cert['%s x %s' % (nm, bn)] = float((det & (Ls * finite(bound) < marg)).mean())
    # attacker-needs-to-move-score: shift needed vs achieved (what a tight certificate would have to separate)
    cert['zero-influence (rigorous, exact zero shift)'] = float((det & trivial).mean())
    cert['achievable_if_tight (detected clean and still detected attacked, fixed clean cutoff)'] = float(
        ((pc[mal] <= cut_c) & (pa[mal] <= cut_c)).mean())
    res['certified_fraction'] = cert
    res['certificate_constants'] = {'L_p_median': L_med, 'L_p_p99': L_p99, 'L_p_max': L_max, 'L_global': L_glob,
                                    'G_p99': G99, 'G_max': Gmax}
    # ratio of the required shift to the observed: how loose the Lipschitz step is
    ok = det & (obs > 1e-9)
    res['mal']['allowed_shift_over_obs_localL'] = q(marg[ok] / (L_loc[ok] * obs[ok] + 1e-12))
    res['mal']['bound_over_obs_heur_G99'] = q(G99 * b_heur[ok] / obs[ok])
    res['mal']['bound_over_obs_cons_G99'] = q(G99 * finite(b_cons[ok]) / obs[ok])
    arrays = dict(mal_idx=mal, mal_t=mt, mal_u=mu, mal_v=mv, p_clean=pc[mal], p_att=pa[mal], margin=marg, dz_u=dzu, dz_v=dzv,
                  rho_n2_u=nd['rho_n2'][nu], rho_n2_v=nd['rho_n2'][nv], rho_n1_u=nd['rho_n1'][nu], rho_n1_v=nd['rho_n1'][nv],
                  R2m_u=R2m[nu], R2m_v=R2m[nv], L_local=L_loc, b_heur=b_heur, b_cons=b_cons)
    return res, arrays


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--plans', nargs='+', required=True, help='label=path.pt')
    ap.add_argument('--tau0', type=float, default=0.1)
    ap.add_argument('--cap', type=int, default=30)
    ap.add_argument('--fam_count', type=int, default=9)
    ap.add_argument('--fpr', type=float, default=0.01)
    ap.add_argument('--cpu', type=int, default=0)
    c = ap.parse_args()
    R.set_seed(0)
    torch.backends.cudnn.enabled = False
    device = torch.device('cpu') if c.cpu else torch.device('cuda')
    from rona_attack import load_model
    a, s, times, loader, model, h0 = load_model(c.tag, device)
    model.eval()
    RH.CFG.update(trust=True, trust_mode='frozen', tau0=c.tau0, cap=c.cap, inject_familiar=True, fam_count=c.fam_count)
    h0c, _ = spinup.get_cutoff(model, h0, times, {'val_nratio': 1}, s.fpweight, False, device, 'All', s.mc)
    out_dir = os.path.join(R.OUT_ROOT, c.tag)
    C = forward_all(model, h0c, times, s, loader, device, None)
    for item in c.plans:
        label, path = item.split('=', 1)
        plan = torch.load(path, map_location='cpu')
        A = forward_all(model, h0c, times, s, loader, device, plan)
        res, arrays = measure(C, A, c.fpr)
        res['plan'] = os.path.basename(path)
        res['label'] = label
        fn = os.path.join(out_dir, 'cert_measure_%s' % label)
        json.dump(res, open(fn + '.json', 'w'), indent=1)
        np.savez_compressed(fn + '.npz', **arrays)
        print_table(res)
        del A
        torch.cuda.empty_cache()


def print_table(r):
    f = lambda d, k='p50': ('%.3g' % d.get(k, float('nan'))) if d.get('n') else '-'
    print('=== %s (%s): n_mal %d, n_inj %d, cutoff_clean %.4f; SR clean %.1f%%, attacked %.1f%% (matched FPR), fixed-cut %.1f%%'
          % (r['label'], r['plan'], r['n_mal'], r['n_inj'], r['cutoff_clean'], 100 * r['SR_clean_m'], 100 * r['SR_att_m'],
             100 * r['SR_att_fixedcut']))
    for nm in ('dst', 'src'):
        t = r['attacked_nodes'][nm]
        print('  %s nodes (%d): rho_n1 p50/p99/max %s/%s/%s | rho_n2 %s/%s/%s | rho_a2 %s/%s/%s'
              % (nm, t['n_nodes'], f(t['rho_n1']), f(t['rho_n1'], 'p99'), f(t['rho_n1'], 'max'), f(t['rho_n2']),
                 f(t['rho_n2'], 'p99'), f(t['rho_n2'], 'max'), f(t['rho_a2']), f(t['rho_a2'], 'p99'), f(t['rho_a2'], 'max')))
        print('     d_out1 p50/p99 %s/%s vs R1max %s | d_out2 %s/%s vs R2max %s | d_z %s/%s (|z| %s) | dloc2/R2max p50/p99 %s/%s'
              % (f(t['d_out1']), f(t['d_out1'], 'p99'), f(t['R1_max']), f(t['d_out2']), f(t['d_out2'], 'p99'), f(t['R2_max']),
                 f(t['d_z']), f(t['d_z'], 'p99'), f(t['norm_z_clean']), f(t['ratio_dloc2_over_R2max']),
                 f(t['ratio_dloc2_over_R2max'], 'p99')))
    d = r['decoder']
    print('  decoder |grad p| benign median/p99/max %s/%s/%s ; |grad logit| median/p99/max %s/%s/%s ; global L %.3g'
          % (f(d['grad_p_benign']), f(d['grad_p_benign'], 'p99'), f(d['grad_p_benign'], 'max'), f(d['grad_logit_benign']),
             f(d['grad_logit_benign'], 'p99'), f(d['grad_logit_benign'], 'max'), d['L_global_quarter_sqrt2_maxnorm']))
    m = r['mal']
    print('  dst nodes: frac rho_n2>=0.5 %.1f%%, frac benign-radius R2~0 %.1f%%; zero-influence mal edges %.1f%% (SR there %s, influenced SR %s); bound applicable %.1f%%'
          % (100 * r['attacked_nodes']['dst']['frac_rho_n2_ge_half'], 100 * r['attacked_nodes']['dst']['frac_R2_zero'],
             100 * m['frac_zero_influence'], m['SR_att_zero_influence'], m['SR_att_influenced'], 100 * m['frac_bound_applicable']))
    print('  malicious: clean-detected %.1f%%, endpoint rho2>0 %.1f%%; margin median %s; |score shift| median/p99 %s/%s; dz_obs median/p99 %s/%s'
          % (100 * m['frac_clean_detected'], 100 * m['frac_endpoint_rho2_gt0'], f(m['margin_detected']), f(m['score_shift_abs']),
             f(m['score_shift_abs'], 'p99'), f(m['dz_endpoint_obs']), f(m['dz_endpoint_obs'], 'p99')))
    print('  certified fraction of malicious edges (Lipschitz x shift bound < margin):')
    for k, v in r['certified_fraction'].items():
        print('     %-72s %5.1f%%' % (k, 100 * v))


if __name__ == '__main__':
    main()
