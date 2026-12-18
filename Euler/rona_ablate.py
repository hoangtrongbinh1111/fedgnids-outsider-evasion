'''
Random context-ablation scoring (RCA), test time only, no retraining, no labels (2026-12-14).

For a saved attack plan (or the clean graph) the scored graph is ablated K times: every edge of every window
is kept with probability q (secret seed), the detector is run over the ablated graph, and the ORIGINAL edge list is
scored with the resulting node embeddings. An edge keeps K scores p_1..p_K; the defender uses min_k p_k (most
anomalous), mean_k p_k, or the plain score p_0. A covering edge that carries the evasion is absent from part of the
samples, so the malicious edge it covers is scored without it in those samples.

Per-edge scores are dumped to Exps/rona/<tag>/ablate_<name>_q<q>_K<K>.npz; metrics are computed offline at a
matched false-positive rate (see rona_ablate_eval.py).

    python Euler/rona_ablate.py --tag F_entente_gmedn_s0 --plugin_trust frozen --tau0 0.1 --cap 30 \
        --familiar_cover 1 --fam_count 9 --q 0.7 --K 8 --plans clean Exps/rona/F_entente_gmedn_s0/plan_b1_ptfrozen_famk9_famcov_pb24_c30_k9_t0.1_c30.pt
'''
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rona_run as R
import spinup
from loaders import rona_hooks as RH
from loaders.tdata import TData
from models.euler_detector import DetectorEncoder


def run_plan(model, h0_train, times, s, loader, device, plan, q, K, seed):
    model.eval()
    RH.CFG['inject']['val'] = {}
    h0, _ = spinup.get_cutoff(model, h0_train, times, {'val_nratio': 1}, s.fpweight, False, device, 'All', s.mc)
    RH.CFG['inject']['test'] = plan or {}
    DetectorEncoder.load_new_data(model.gcns, loader, R.data_kwargs(times, 'test', 'All', s.mc))
    RH.CFG['inject']['test'] = {}
    data = model.gcns.module.data
    eis, ews, trust = list(data.eis), list(data.ews), list(data.trust)
    g = torch.Generator().manual_seed(seed)

    def scores():
        zs = model.forward(TData.TEST, h0=h0.to(device), no_grad=True)
        return np.concatenate([model.gcns.decode(eis[t].to(device), zs[t], True).cpu().numpy() for t in range(data.T)])

    with torch.no_grad():
        p0 = scores()
        pk = []
        for k in range(K):
            keeps = [torch.rand(eis[t].size(1), generator=g) < q for t in range(data.T)]
            data.eis = [eis[t][:, keeps[t]] for t in range(data.T)]
            data.ews = [ews[t][keeps[t]] for t in range(data.T)]
            data.trust = [trust[t][keeps[t]] for t in range(data.T)]
            model.gcns.module._batch_cache = {}      # the embedder caches the batched graph per data object
            zs = model.forward(TData.TEST, h0=h0.to(device), no_grad=True)
            pk.append(np.concatenate([model.gcns.decode(eis[t].to(device), zs[t], True).cpu().numpy() for t in range(data.T)]))
            print('sample %d/%d done' % (k + 1, K), flush=True)
        data.eis, data.ews, data.trust = eis, ews, trust
        model.gcns.module._batch_cache = {}
    y = np.concatenate([(data.ys[t] > 0).numpy() for t in range(data.T)])
    inj = np.concatenate([data.injected[t].numpy() for t in range(data.T)])
    tt = np.concatenate([np.full(eis[t].size(1), t) for t in range(data.T)])
    return {'p0': p0, 'pk': np.stack(pk) if pk else np.zeros((0, len(p0))), 'y': y, 'inj': inj, 't': tt,
            'cutoff': float(model.cutoff)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--plans', nargs='+', default=['clean'])
    ap.add_argument('--plugin_trust', default='frozen', choices=['frozen', 'causal'])
    ap.add_argument('--tau0', type=float, default=0.1)
    ap.add_argument('--cap', type=int, default=30)
    ap.add_argument('--familiar_cover', type=int, default=1)
    ap.add_argument('--fam_count', type=int, default=9)
    ap.add_argument('--q', type=float, default=0.7)
    ap.add_argument('--K', type=int, default=8)
    ap.add_argument('--seed', type=int, default=777)
    ap.add_argument('--prefix', default='ablate')
    ap.add_argument('--cpu', type=int, default=0)
    c = ap.parse_args()
    R.set_seed(0)
    torch.backends.cudnn.enabled = False
    device = torch.device('cpu') if c.cpu else torch.device('cuda')
    from rona_attack import load_model
    a, s, times, loader, model, h0 = load_model(c.tag, device)
    RH.CFG.update(trust=True, trust_mode=c.plugin_trust, tau0=c.tau0, cap=c.cap)
    if c.familiar_cover:
        RH.CFG['inject_familiar'] = True
        RH.CFG['fam_count'] = c.fam_count
    out_dir = os.path.join(R.OUT_ROOT, c.tag)
    for pl in c.plans:
        plan = None if pl == 'clean' else torch.load(pl, map_location='cpu')
        res = run_plan(model, h0, times, s, loader, device, plan, c.q, c.K, c.seed)
        name = 'clean' if pl == 'clean' else os.path.splitext(os.path.basename(pl))[0]
        fn = os.path.join(out_dir, '%s_%s_q%g_K%d.npz' % (c.prefix, name, c.q, c.K))
        np.savez_compressed(fn, **res)
        print('ABLATE', fn, json.dumps({'n': int(len(res['y'])), 'inj': int(res['inj'].sum())}), flush=True)


if __name__ == '__main__':
    main()
