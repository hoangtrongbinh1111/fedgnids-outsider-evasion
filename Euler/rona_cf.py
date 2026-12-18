'''
Footprint signals as a second detection channel (2026-12-15), test time only, no labels, no retraining.

Signals computed from the observed (possibly attacked) graph only:
  S1  counterfactual consistency: every edge is scored with the full window graph and with a trusted-only graph
      (message passing restricted to edges with pair-history count >= c_hi, or after dropping the lowest-count x% of
      incoming edges of every node). s1a = |logit_full - logit_trusted|, s1s = logit_full - logit_trusted.
  S2  node-embedding drift ||z_{v,t} - z_{v,t-1}||, standardised per degree bucket on the clean validation data;
      an edge takes the max over its endpoints (S2g after the GRU, S2e before the GRU).
  S3  union flag: edge flagged if p < cutoff_p OR signal > thr, the two cutoffs calibrated so that the union FPR on
      benign (non-injected) edges equals the target (1%); alpha = share of the budget given to the score.

usage (from ENTENTE/):
  python Euler/rona_cf.py --tag F_entente_gmedn_s0 --plans clean <plan1.pt> <plan2.pt> --out Exps/rona/F_entente_gmedn_s0/cf_dump.npz
Dumps all per-edge signals, then prints the evaluation (rona_cf_eval in the same file, also usable offline).
'''
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rona_run as R, spinup
from loaders import rona_hooks as RH
from loaders.tdata import TData
from models.euler_detector import DetectorEncoder

EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def keep_masks(data, eis, kind, arg):
    '''Per-window boolean keep masks of the trusted-only graph.'''
    n = data.num_nodes
    out = []
    for t in range(data.T):
        c = data.hist_counts[t]
        if kind == 'chi':
            out.append(c >= arg)
        else:   # 'lowx': per destination, drop the lowest-count arg-fraction of incoming edges (ties by order)
            dst = eis[t][1]
            order = torch.argsort(dst * 100000 + c.clamp(max=99999).long(), stable=True)
            d_sorted = dst[order]
            deg = torch.bincount(dst, minlength=n)
            start = torch.cumsum(deg, 0) - deg
            rank = torch.arange(len(order)) - start[d_sorted]
            frac = (rank.float() + 0.5) / deg[d_sorted].float()
            keep = torch.zeros(len(order), dtype=torch.bool)
            keep[order] = frac > arg
            out.append(keep)
    return out


def edge_signals(model, h0, device, data, eis, ews, trust, p_full, zs, z_enc, bucket_stats):
    '''drift signals from embeddings (T,N,d)'''
    T, N = zs.shape[0], zs.shape[1]
    res = {}
    for nm, Z in (('g', zs), ('e', z_enc)):
        d = torch.zeros(T, N, device=Z.device)
        d[1:] = (Z[1:] - Z[:-1]).norm(dim=-1)
        res[nm] = d.cpu()
    return res


def deg_bucket(data, t, N):
    d = torch.bincount(data.eis[t].flatten(), minlength=N)
    return torch.clamp(torch.log2(d.float() + 1).floor().long(), max=15)


def run_graph(model, h0, times, s, loader, device, plan, phase, variants):
    model.eval()
    RH.CFG['inject']['val'] = {}
    h0c, _ = spinup.get_cutoff(model, h0, times, {'val_nratio': 1}, s.fpweight, False, device, 'All', s.mc)
    if phase == 'val':
        RH.CFG['inject']['test'] = {}
        DetectorEncoder.load_new_data(model.gcns, loader, R.data_kwargs(times, 'val', 'All', s.mc))
        h_start = h0.to(device)
    else:
        RH.CFG['inject']['test'] = plan or {}
        DetectorEncoder.load_new_data(model.gcns, loader, R.data_kwargs(times, 'test', 'All', s.mc))
        RH.CFG['inject']['test'] = {}
        h_start = h0c.to(device)
    data = model.gcns.module.data
    T, N = data.T, data.num_nodes
    eis, ews, trust = list(data.eis), list(data.ews), list(data.trust)
    cat = lambda f: np.concatenate([f(t) for t in range(T)])

    def fwd():
        z_enc = model.gcns.module(TData.TEST, True)
        zs = model.forward(TData.TEST, h0=h_start, no_grad=True)
        p = cat(lambda t: model.gcns.decode(eis[t].to(device), zs[t], True).cpu().numpy())
        return p, zs, z_enc

    with torch.no_grad():
        p0, zs, z_enc = fwd()
        drift = edge_signals(model, h0, device, data, eis, ews, trust, p0, zs, z_enc, None)
        out = {'p0': p0}
        # per-edge degree bucket features and node drift of endpoints, kept raw; standardised offline
        for nm in ('g', 'e'):
            dm = drift[nm]
            out['dmax_' + nm] = cat(lambda t: torch.maximum(dm[t][eis[t][0]], dm[t][eis[t][1]]).numpy())
            out['ddst_' + nm] = cat(lambda t: dm[t][eis[t][1]].numpy())
            out['dsrc_' + nm] = cat(lambda t: dm[t][eis[t][0]].numpy())
        out['bk_src'] = cat(lambda t: deg_bucket(data, t, N)[eis[t][0]].numpy())
        out['bk_dst'] = cat(lambda t: deg_bucket(data, t, N)[eis[t][1]].numpy())
        for name, (kind, arg) in variants.items():
            km = keep_masks(data, eis, kind, arg)
            data.eis = [eis[t][:, km[t]] for t in range(T)]
            data.ews = [ews[t][km[t]] for t in range(T)]
            data.trust = [trust[t][km[t]] for t in range(T)]
            model.gcns.module._batch_cache = {}
            z_enc2 = model.gcns.module(TData.TEST, True)
            zs2 = model.forward(TData.TEST, h0=h_start, no_grad=True)
            pt = cat(lambda t: model.gcns.decode(eis[t].to(device), zs2[t], True).cpu().numpy())
            out['pt_' + name] = pt
            out['kept_' + name] = cat(lambda t: km[t].numpy())
            print('variant', name, 'kept %.3f' % float(out['kept_' + name].mean()), flush=True)
        data.eis, data.ews, data.trust = eis, ews, trust
        model.gcns.module._batch_cache = {}
    ys = cat(lambda t: (data.ys[t] > 0).numpy()) if getattr(data, 'ys', None) is not None else np.zeros(len(p0), bool)
    inj = getattr(data, 'injected', None)
    out['y'] = ys
    out['inj'] = cat(lambda t: inj[t].numpy()) if inj is not None else np.zeros(len(p0), bool)
    out['cnt'] = cat(lambda t: data.hist_counts[t].numpy())
    out['t'] = np.concatenate([np.full(eis[t].size(1), t) for t in range(T)])
    return out


VARIANTS = {'chi10': ('chi', 10), 'chi20': ('chi', 20), 'chi30': ('chi', 30), 'low30': ('lowx', 0.3), 'low50': ('lowx', 0.5)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--plans', nargs='+', default=['clean'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--tau0', type=float, default=0.1)
    ap.add_argument('--cap', type=int, default=30)
    ap.add_argument('--fam_count', type=int, default=9)
    c = ap.parse_args()
    if os.path.exists(c.out):
        sys.exit('refusing to overwrite ' + c.out)
    R.set_seed(0)
    torch.backends.cudnn.enabled = False
    device = torch.device('cuda')
    from rona_attack import load_model
    a, s, times, loader, model, h0 = load_model(c.tag, device)
    RH.CFG.update(trust=True, trust_mode='frozen', tau0=c.tau0, cap=c.cap, inject_familiar=True, fam_count=c.fam_count)
    dump = {}
    r = run_graph(model, h0, times, s, loader, device, None, 'val', {})
    dump.update({'val_' + k: v for k, v in r.items()})
    for i, pl in enumerate(c.plans):
        plan = None if pl == 'clean' else torch.load(pl, map_location='cpu')
        nm = 'clean' if pl == 'clean' else 'att%d' % i
        r = run_graph(model, h0, times, s, loader, device, plan, 'test', VARIANTS)
        dump.update({nm + '_' + k: v for k, v in r.items()})
        print('graph', nm, os.path.basename(pl), 'E', len(r['p0']), 'inj', int(r['inj'].sum()), 'mal', int(r['y'].sum()), flush=True)
        torch.cuda.empty_cache()
    dump['plans'] = np.array([os.path.basename(p) for p in c.plans])
    np.savez_compressed(c.out, **dump)
    print('saved', c.out)


if __name__ == '__main__':
    main()
