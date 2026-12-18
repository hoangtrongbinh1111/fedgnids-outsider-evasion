'''
RoNA experiment driver: train a (federated) Euler GNIDS on OpTC with a chosen
neighborhood aggregator, evaluate it clean, and save a checkpoint that the attack
script (rona_attack.py) reuses.

Example (ENTENTE baseline, K=3):
    python Euler/rona_run.py --fed Momentum --agg gcn --tag entente_gcn_s0
'''
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loaders.load_optc as optc
import spinup
from fl_utils import build_random_graph
from loaders import rona_hooks as RH
from loaders.tdata import TData
from models import embedders
from models.embedders import detector_rgcn_rref
from models.euler_detector import DetectorEncoder, DetectorRecurrent
from models.recurrent import GRU
from run import load_machine_clusters

AUX = './Euler/'
OUT_ROOT = './Exps/rona/'


def _release_cuda_cache(*_):
    # spinup calls this no-op hook after every client step; returning cached blocks lets a
    # second GPU process (e.g. an attack job) share the card without WDDM paging.
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


spinup.calculate_model_memory_cost = _release_cuda_cache


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--fed', default='Momentum', choices=['Momentum', 'FedAvg', 'WeightedFedAvg', 'FedProx', 'None'])
    ap.add_argument('--K', type=int, default=3)
    ap.add_argument('--cluster_fname', default=None)
    ap.add_argument('--agg', default='gcn', choices=['gcn', 'mean', 'guard', 'gmed', 'gmedn'])
    ap.add_argument('--fl_fix', type=int, default=1,
                    help='1: clients start from the global init, norm bounding clips the '
                         'update delta (paper Eq.10) and the ENTENTE weighted average is '
                         'normalized (see momentum_agg); 0: released code')
    ap.add_argument('--iters', type=int, default=3)
    ap.add_argument('--trust', type=int, default=0)
    ap.add_argument('--tau0', type=float, default=0.1)
    ap.add_argument('--cap', type=int, default=3)
    ap.add_argument('--trust_mode', default='frozen', choices=['frozen', 'causal'])
    ap.add_argument('--fedT', type=int, default=10)
    ap.add_argument('--lr', type=float, default=0.005)
    ap.add_argument('--hidden', type=int, default=32)
    ap.add_argument('--zdim', type=int, default=16)
    ap.add_argument('--fpweight', type=float, default=0.6)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--cpu', type=int, default=0)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--train_inject', default=None, help='pickle of {snapshot: 2xm edges} injected in training')
    ap.add_argument('--ew_fix', type=int, default=0,
                    help='1: windows whose event counts have zero or undefined std give every edge weight 0.5 '
                         'instead of 0 (rona_hooks.fixed_std_edge_w); applied in training and evaluation')
    ap.add_argument('--fed_gru', type=int, default=0,
                    help='1: every client and the server model get their own copy of the GRU, so the GRU is '
                         'trained locally and aggregated by the server like the encoder (the released loop '
                         'passes one shared GRU object to all models)')
    ap.add_argument('--reset_grad', type=int, default=0,
                    help='1: clear gradients after every optimizer step (the released loop never '
                         'calls zero_grad, so each Adam step uses gradients accumulated since round 1)')
    ap.add_argument('--local_steps', type=int, default=1,
                    help='full-batch optimizer steps per client per round (the released loop takes 1); '
                         'use with --reset_grad 1')
    ap.add_argument('--arch', default='euler', choices=['euler', 'argus'],
                    help='encoder: two-layer Euler GCN (default) or the four-layer Argus encoder of the ENTENTE code')
    ap.add_argument('--local_client', default=None,
                    help='train one non-federated model on the view of this silo only (its subgraph '
                         'plus one-hop cross-silo edges) and evaluate it on that view')
    ap.add_argument('--inject_client', default=None,
                    help='with --train_inject: a malicious client that adds the planned edges to its own '
                         'training data only (no 1-hop visibility rule); the other silos and the pooled '
                         'history used for trust never see them')
    ap.add_argument('--insider', type=int, default=None,
                    help='index of a malicious client whose update is scaled by --insider_lambda before '
                         'the server aggregates it (model replacement; the server still bounds its norm)')
    ap.add_argument('--insider_lambda', type=float, default=1.0)
    ap.add_argument('--server_agg', default='weighted', choices=['weighted', 'median'],
                    help='server aggregation of the norm-bounded client models: ENTENTE weighted average '
                         'or coordinate-wise median')
    ap.add_argument('--tag', required=True)
    a = ap.parse_args(argv)
    if a.cluster_fname is None:
        a.cluster_fname = {3: 'optc_2_2.json', 4: 'optc_3_3.json'}.get(a.K, 'optc_2_2.json')
    return a


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    if os.environ.get('NO_CUDNN'):
        torch.backends.cudnn.enabled = False     # cuDNN RNN workspace allocation fails on this machine (2026-12-14)
    torch.backends.cudnn.benchmark = False


def pick_device(a):
    if a.cpu or not torch.cuda.is_available():
        torch.set_num_threads(a.threads)
        return torch.device('cpu')
    return torch.device('cuda')


def build_env(a):
    '''Configures hooks/encoder globals and returns (spinup-style args, times, loader).'''
    mc = load_machine_clusters('./data/fl_lanl/ip_dict.json', AUX + a.cluster_fname, 'OPTC')
    RH.CFG.update(trust=bool(a.trust), tau0=a.tau0, cap=a.cap, trust_mode=a.trust_mode, mc=mc,
                  ew_fix=bool(getattr(a, 'ew_fix', 0)),
                  inject_client=getattr(a, 'inject_client', None))
    SERVER.update(insider=getattr(a, 'insider', None), lam=float(getattr(a, 'insider_lambda', 1.0)),
                  agg=getattr(a, 'server_agg', 'weighted'))
    # non-default silo partitions get their own per-silo cache keys (see rona_hooks._cache_path)
    RH.CFG['cluster_tag'] = None if a.cluster_fname in ('optc_2_2.json', 'optc_3_3.json') else a.cluster_fname
    embedders.RGCN.AGG = a.agg
    embedders.RGCN.ITERS = a.iters
    embedders.ARCH = getattr(a, 'arch', 'euler')
    loader = RH.wrap_loader(optc.load_optc_dist)
    spinup.LOAD_FN = loader

    s = argparse.Namespace(
        fed=a.fed, rnn=GRU, impl='DETECT', dataset='OPTC_RONA_' + a.tag, encoder_name='GCN',
        client_list=[str(x) for x in range(a.K)], client_number=a.K, client='Fed', mc=mc,
        fedopt_epoch=5, poison=False, poison_defense=False, nb_defense=False, dp_defense=False,
        cdp_defense=False, personalization=False, equal_weights=False, flows=False,
        similarity=[1.0 / a.K] * a.K, fpweight=a.fpweight)
    delta = int(0.1 * 3600)
    tr_start, tr_end = 0, optc.DATE_OF_EVIL_LANL
    val = max((tr_end - tr_start) // 20, delta * 2)
    times = {'tr_start': tr_start, 'tr_end': tr_end - val, 'val_start': tr_end - val,
             'val_end': tr_end, 'te_times': [(tr_end, optc.TIMES['all'])], 'delta': delta}
    RH.CFG['tr_start'] = tr_start
    tr_args = {'epochs': a.fedT, 'min': 1, 'nratio': 1, 'val_nratio': 1, 'fedT': a.fedT,
               'fedMu': 0.05, 'lr': a.lr, 'patience': 100, 'local_steps': getattr(a, 'local_steps', 1)}
    return s, times, loader, tr_args


def data_kwargs(times, phase, client, mc, device=None):
    if phase == 'train':
        kw = {'start': times['tr_start'], 'end': times['tr_end'], 'is_test': False}
    elif phase == 'val':
        kw = {'start': times['val_start'], 'end': times['val_end'], 'is_test': False}
    else:
        kw = {'start': times['te_times'][0][0], 'end': times['te_times'][0][1], 'is_test': True}
    kw.update(delta=times['delta'], use_flows=False, client=client, mc=mc)
    if device is not None:
        kw['device'] = device
    return kw


# malicious-client and server-aggregation settings used by momentum_agg (set in build_env)
SERVER = {'insider': None, 'lam': 1.0, 'agg': 'weighted'}


def clip_delta(w, M, fed_model):
    '''Norm bounding as in ENTENTE Eq.10: w <- w_fed + delta * min(1, M / ||delta||), with
    ||delta|| the sum of per-tensor norms as in the released clip_update. A non-finite
    update is dropped (the client keeps the global weights).'''
    delta = {k: w[k] - fed_model[k] for k in w}
    norm = sum(torch.norm(v.float()) for v in delta.values())
    if not torch.isfinite(norm):
        print('NONFINITE_UPDATE dropped')
        return {k: fed_model[k].clone() for k in w}
    sf = 1.0 if norm <= M else M / norm
    print('scaling_factor: ', sf)
    return {k: fed_model[k] + sf * delta[k] for k in w}


def momentum_agg(w, w_fed, client_list, similarity, defense=False):
    '''ENTENTE aggregation (non-defense branch of fl_utils.Momentum) with a normalized
    weighted average. The released code starts w_avg at a_0 * w_0 and then adds a_0 * w_0
    again in the loop while dividing by sum(a) = 1, so every round multiplies the global
    weights by ~(1 + a_0) and biases them toward client 0; training diverges (NaN by
    round ~15). ACS weights (0.8 * S^Jac + 0.2 * softmax(mass * velocity)) and norm
    bounding are unchanged.'''
    import fl_utils
    ins = SERVER['insider']
    if ins is not None and SERVER['lam'] != 1.0 and w[ins] is not None:
        # the malicious client sends w_fed + lambda * delta; the server sees only this update
        w = list(w)
        lam = SERVER['lam']
        if lam < 0:
            # lambda < 0: scale the update to exactly the norm bound of the server (stays unclipped)
            nrm = sum(torch.norm((w[ins][k] - w_fed[k]).float()) for k in w[ins] if w[ins][k].is_floating_point())
            lam = float(5.0 / nrm) if nrm > 0 else 1.0
            print('insider scale to bound: lambda = %.3f' % lam)
        w[ins] = {k: (w_fed[k] + lam * (w[ins][k] - w_fed[k])) if w[ins][k].is_floating_point()
                  else w[ins][k] for k in w[ins]}
    idx = [i for i, wi in enumerate(w) if wi is not None]
    client_weights = torch.tensor(fl_utils.calculate_client_weights2(similarity, w))
    moms = []
    for i in idx:
        mass, velocity = fl_utils.calculate_contribution_metrics(w[i], w_fed)
        moms.append(mass * velocity)
    weights = 0.8 * client_weights + 0.2 * torch.softmax(torch.tensor(moms), dim=0)
    print('Weights: ', weights)
    clipped = [clip_delta(w[i], 5, w_fed) for i in idx]
    if SERVER['agg'] == 'median':
        return {k: (torch.stack([c[k] for c in clipped]).median(dim=0).values
                    if clipped[0][k].is_floating_point() else clipped[0][k]) for k in clipped[0]}
    tot = weights.sum()
    return {k: sum(weights[j] * clipped[j][k] for j in range(len(idx))) / tot for k in clipped[0]}


def apply_fl_fix():
    import fl_utils
    fl_utils.clip_update = clip_delta
    spinup.clip_update = clip_delta
    spinup.Momentum = momentum_agg


def sync_client_init(rrefs_dict):
    '''Standard FL: every client starts from the global model's encoder weights.'''
    fed = rrefs_dict['fed'].module
    for k, r in rrefs_dict.items():
        if k != 'fed':
            for name in ('c1', 'c2', 'c3', 'c4'):
                if hasattr(fed, name):
                    getattr(r.module, name).load_state_dict(getattr(fed, name).state_dict())


def train(a, s, times, loader, tr_args, device):
    worker_args = [a.hidden, a.hidden]
    rnn_args = [a.hidden, a.hidden, a.zdim]
    if a.train_inject:
        RH.CFG['inject']['train'] = torch.load(a.train_inject)
    if getattr(a, 'reset_grad', 0):
        # every optimizer in spinup is torch.optim.Adam; clearing the gradients right after each
        # step gives the usual zero_grad -> backward -> step loop. The shared GRU then also
        # receives only the current client's gradient in each step.
        _step = torch.optim.Adam.step

        def step_and_clear(self, *args, **kw):
            out = _step(self, *args, **kw)
            self.zero_grad(set_to_none=True)
            return out
        torch.optim.Adam.step = step_and_clear
    if getattr(a, 'fed_gru', 0) and a.fed != 'None':
        # train_fed builds one GRU and passes it to every DetectorRecurrent; give each model an
        # identical copy instead. fed_combine averages the full state dicts (GRU included) and
        # loads the result into every model, so the GRU is then federated like the encoder.
        import copy
        _DR = spinup.DetectorRecurrent

        def own_gru(rnn, *args, **kw):
            return _DR(copy.deepcopy(rnn), *args, **kw)
        spinup.DetectorRecurrent = own_gru
    t0 = time.time()
    if a.fed == 'None' or a.local_client is not None:
        s.client = 'All' if a.local_client is None else str(a.local_client)
        rrefs = detector_rgcn_rref(loader, data_kwargs(times, 'train', s.client, s.mc, device), *worker_args)
        model, h0, _ = spinup.train(rrefs, tr_args, s, rnn_args, device)
    else:
        if a.fed == 'Momentum':
            global_G = build_random_graph(s.mc)
            s.similarity = []
        rrefs_dict = {}
        for c in s.client_list:
            rrefs = detector_rgcn_rref(loader, data_kwargs(times, 'train', c, s.mc, device), *worker_args)
            rrefs_dict['rrefs-client-' + c] = rrefs
            if a.fed == 'Momentum':
                s.similarity.append(rrefs.module.data.compute_graph_weights(c, global_G)[2])
        rrefs_dict['fed'] = detector_rgcn_rref(loader, data_kwargs(times, 'train', 'All', s.mc, device), *worker_args)
        if a.fl_fix:
            apply_fl_fix()
            sync_client_init(rrefs_dict)
        model, h0, _, _, _ = spinup.train_fed(rrefs_dict, tr_args, s, rnn_args, device, device, times, OUT_ROOT)
    RH.CFG['inject']['train'] = {}
    return model, h0, time.time() - t0


def evaluate(model, h0_train, times, s, loader, device, test_inject=None, return_raw=False, client='All'):
    '''Clean or attacked evaluation on the OpTC test period. Injected edges are excluded
    from the metrics; SR = fraction of malicious edges scored above the cutoff (missed).
    client != 'All': the silo scores its own view (its subgraph plus one-hop cross-silo edges)
    with its own validation cutoff.'''
    model.eval()
    RH.CFG['inject']['val'] = {}
    h0, _ = spinup.get_cutoff(model, h0_train, times, {'val_nratio': 1}, s.fpweight, False, device, client, s.mc)
    RH.CFG['inject']['test'] = test_inject or {}
    DetectorEncoder.load_new_data(model.gcns, loader, data_kwargs(times, 'test', client, s.mc))
    RH.CFG['inject']['test'] = {}
    with torch.no_grad():
        zs = model.forward(TData.TEST, h0=h0.to(device), no_grad=True)
        data = model.gcns.module.data
        P, Y, INJ, TT, BST = [], [], [], [], []
        boosted = getattr(data, 'boosted', None)
        for t in range(data.T):
            ei = data.eis[t].to(device)
            P.append(model.gcns.decode(ei, zs[t], True).cpu().numpy())
            Y.append((data.ys[t] > 0).numpy())
            INJ.append(data.injected[t].numpy())
            TT.append(np.full(ei.size(1), t))
            BST.append(boosted[t].numpy() if boosted is not None else np.zeros(ei.size(1), dtype=bool))
    p, y, inj, tt = np.concatenate(P), np.concatenate(Y), np.concatenate(INJ), np.concatenate(TT)
    bst = np.concatenate(BST)
    # boosted edges (existing connections with extra events) stay in every metric; their own
    # flags are reported separately (benign boosted edges only)
    bst_ben = bst & ~y
    boost_stats = {'n_boosted': int(bst.sum()), 'n_boosted_mal': int((bst & y).sum()),
                   'boost_flag_rate': float((p[bst_ben] <= float(model.cutoff)).mean()) if bst_ben.any() else 0.0}
    cutoff = float(model.cutoff)
    # an injected edge that is itself flagged still raises an alert for the defender
    inj_flag = p[inj] <= cutoff
    p_inj_all = p[inj]
    alarmed_t = set(tt[inj][inj_flag].tolist())
    keep = ~inj
    p, y, tt = p[keep], y[keep], tt[keep]
    flag = p <= cutoff
    quiet = np.array([t not in alarmed_t for t in tt[y]], dtype=bool)
    # a silo view may hold no malicious edge (the small subnets): ranking metrics are then undefined
    has = bool(y.any()) and not bool(y.all())
    res = {
        'AP': float(average_precision_score(y, 1 - p)) if has else float('nan'),
        'AUC': float(roc_auc_score(y, 1 - p)) if has else float('nan'),
        'cutoff': cutoff,
        'TPR': float(flag[y].mean()),
        'FPR': float(flag[~y].mean()),
        'SR': float(1 - flag[y].mean()),
        'n_mal': int(y.sum()),
        'n_edges': int(len(y)),
        'n_injected': int(inj.sum()),
        'inj_flag_rate': float(inj_flag.mean()) if inj.any() else 0.0,
        # missed malicious edges in snapshots where no injected edge raised an alert
        'SR_stealthy': float((~flag[y] & quiet).mean()),
        'mal_score_mean': float(p[y].mean()),
    }
    if os.environ.get('MATCH_FPR'):
        # operating-point-matched read-out (2026-12-14): the cutoff is the MATCH_FPR quantile of the benign
        # test scores of this very evaluation, so that configurations with different benign score
        # distributions are compared at the same test false-positive rate
        cm = float(np.quantile(p[~y], float(os.environ['MATCH_FPR'])))
        fm = p <= cm
        res.update({'cutoff_m': cm, 'FPR_m': float(fm[~y].mean()), 'SR_m': float(1 - fm[y].mean()),
                    'inj_flag_rate_m': float((p_inj_all <= cm).mean()) if inj.any() else 0.0})
    if boost_stats['n_boosted']:
        res.update(boost_stats)
    if return_raw:
        return res, {'p': p, 'y': y}
    return res


def main():
    a = get_args()
    set_seed(a.seed)
    device = pick_device(a)
    out = os.path.join(OUT_ROOT, a.tag)
    os.makedirs(out, exist_ok=True)
    os.makedirs('./Exps/FL/', exist_ok=True)
    os.makedirs('./Exps/result/', exist_ok=True)
    s, times, loader, tr_args = build_env(a)
    model, h0, tr_time = train(a, s, times, loader, tr_args, device)
    torch.save({'state': model.state_dict(), 'h0': h0.detach().cpu(), 'args': vars(a)},
               os.path.join(out, 'ckpt.pt'))
    res = evaluate(model, h0, times, s, loader, device,
                   client='All' if a.local_client is None else str(a.local_client))
    res.update(train_time=tr_time, **{k: v for k, v in vars(a).items()})
    print('RESULT', json.dumps(res))
    json.dump(res, open(os.path.join(out, 'clean.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
