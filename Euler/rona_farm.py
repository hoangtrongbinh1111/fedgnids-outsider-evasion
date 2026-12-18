'''
Online trust farming against history-aware aggregation (see paper-workspace/p5/GUIDE_online_farming.md).

An outsider that arrives after deployment may open its covering pairs in F windows before the stage it
wants to hide (farming) and then applies its saved attack plan. The detector keeps its history online:

  frozen  history is the training + validation counts only (default of the main experiments)
  causal  every edge present in a window gains one count after the window
  gated   an edge gains a count only if it was NOT flagged (score above the cutoff) in that window

The windows are scored sequentially with the checkpoint's own encoder and GRU (rona_attack.Stepper), with
the trust of every window computed from the live counters.

    python Euler/rona_farm.py --tag F_entente_gmedn_s0 --F 0 3 30 194 --modes frozen causal gated
    python Euler/rona_farm.py --tag F_entente_gmedn_s0 --validate 1          # reproduces replay_plan_b1_ptfrozen.npz
'''
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rona_run as R  # noqa: E402
import spinup  # noqa: E402
from loaders import rona_hooks as RH  # noqa: E402
from models.euler_detector import DetectorEncoder  # noqa: E402
from models.robust_conv import temporal_trust  # noqa: E402

STAGE2 = 234          # first window of the second red-team stage (OpTC test period)
HOURS = 480 * 6 / 60


def as_np(a):
    return a.numpy() if hasattr(a, 'numpy') else np.asarray(a)


def pairs_of(a):
    a = as_np(a)
    return list(zip(a[0].tolist(), a[1].tolist()))


def build_plan(plan, farm_windows, farm_pairs, rate=0):
    '''attack plan of the saved file (stage-2 windows only) plus the farming edges of the gap windows'''
    out = {}
    for t, a in plan.items():
        a = as_np(a)
        if t >= STAGE2 and a.shape[1]:
            out[int(t)] = a
    if farm_pairs:
        fe = np.array(farm_pairs, dtype=np.int64).T
        for i, t in enumerate(farm_windows):
            if rate and rate < len(farm_pairs):
                sel = [farm_pairs[(i * rate + j) % len(farm_pairs)] for j in range(rate)]
                out[int(t)] = np.array(sel, dtype=np.int64).T
            else:
                out[int(t)] = fe
    return out


def run_mode(step, data, h0, cutoff, mode, tau0, cap, base, n, dev, w=1.0, ocap=1e9):
    '''sequential scoring with live history; returns per-edge arrays'''
    online = Counter()
    h = h0.clone()
    P, Y, INJ, T = [], [], [], []
    with torch.no_grad():
        for t in range(data.T):
            ei = data.eis[t]
            keys = (ei[0] * n + ei[1]).tolist()
            cnt = torch.tensor([base[k] + min(online[k], ocap) for k in keys])
            tr = temporal_trust(cnt, tau0, cap).float().to(dev)
            z, h = step(ei.to(dev), data.ews[t].float().to(dev), tr, h)
            p = torch.sigmoid((z[ei[0].to(dev)] * z[ei[1].to(dev)]).sum(1)).cpu().numpy()
            flag = p <= cutoff
            if mode == 'causal':
                for k in set(keys):
                    online[k] += w
            elif mode == 'gated':
                for k, f in zip(keys, flag):
                    if not f:
                        online[k] += w
            P.append(p)
            Y.append((data.ys[t] > 0).numpy())
            INJ.append(data.injected[t].numpy())
            T.append(np.full(ei.size(1), t))
    return {k: np.concatenate(v) for k, v in (('p', P), ('y', Y), ('inj', INJ), ('t', T))}


def summarize(r, cutoff, F, farm_windows):
    p, y, inj, t = r['p'], r['y'], r['inj'].astype(bool), r['t']
    flag = p <= cutoff
    y = y.astype(bool)
    mal = y & ~inj & (t >= STAGE2)
    ben = ~y & ~inj
    fw = np.isin(t, list(farm_windows)) & inj
    att = inj & (t >= STAGE2)
    out = {'F': F, 'miss_stage2': float(1 - flag[mal].mean()), 'n_mal_stage2': int(mal.sum()),
           'benign_alerts_per_hour': float(flag[ben].sum() / HOURS), 'benign_fpr': float(flag[ben].mean())}
    if fw.any():
        out.update(farm_flag_rate=float(flag[fw].mean()), farm_alerts=int(flag[fw].sum()),
                   farm_alert_windows=int(len(np.unique(t[fw & flag]))), farm_edges=int(fw.sum()))
    else:
        out.update(farm_flag_rate=None, farm_alerts=0, farm_alert_windows=0, farm_edges=0)
    out['attack_flag_rate'] = float(flag[att].mean()) if att.any() else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--plan', default='plan_b1_ptfrozen.pt')
    ap.add_argument('--F', type=int, nargs='+', default=[0, 1, 3, 10, 30, 100, 194])
    ap.add_argument('--modes', nargs='+', default=['frozen', 'causal', 'gated'])
    ap.add_argument('--tau0', type=float, default=None)
    ap.add_argument('--cap', type=int, default=None)
    ap.add_argument('--validate', type=int, default=0)
    ap.add_argument('--out', default='farm')
    ap.add_argument('--w', type=float, default=1.0)
    ap.add_argument('--ocap', type=float, default=1e9)
    ap.add_argument('--rate', type=int, default=0)
    ap.add_argument('--threads', type=int, default=8)
    c = ap.parse_args()
    R.set_seed(0)
    torch.set_num_threads(c.threads)
    torch.backends.cudnn.enabled = False
    dev = torch.device('cpu')
    from rona_attack import Stepper, load_model
    a, s, times, loader, model, h0 = load_model(c.tag, dev)
    RH.CFG.update(trust=True, trust_mode='frozen')
    if c.tau0 is not None:
        RH.CFG['tau0'] = c.tau0
    if c.cap is not None:
        RH.CFG['cap'] = c.cap
    tau0, cap = RH.CFG['tau0'], RH.CFG['cap']
    model.eval()
    RH.CFG['inject']['val'] = {}
    with torch.no_grad():
        h0c, _ = spinup.get_cutoff(model, h0, times, {'val_nratio': 1}, s.fpweight, False, dev, 'All', s.mc)
    cutoff = float(model.cutoff)
    step = Stepper(model, dev)
    plan = torch.load(os.path.join(R.OUT_ROOT, c.tag, c.plan), map_location='cpu')
    hist = RH.HISTORY['All']
    base = hist['train'] + hist['val']
    n = None
    res = {'tag': c.tag, 'plan': c.plan, 'w': c.w, 'ocap': c.ocap, 'rate': c.rate, 'cutoff': cutoff, 'tau0': tau0, 'cap': cap, 'runs': []}

    if c.validate:
        RH.CFG['inject']['test'] = plan
        DetectorEncoder.load_new_data(model.gcns, loader, R.data_kwargs(times, 'test', 'All', s.mc))
        RH.CFG['inject']['test'] = {}
        data = model.gcns.module.data
        n = data.num_nodes
        r = run_mode(step, data, h0c, cutoff, 'frozen', tau0, cap, base, n, dev)
        ref = np.load(os.path.join(R.OUT_ROOT, c.tag, 'replay_' + c.plan.replace('.pt', '.npz')))
        d = float(np.abs(ref['p'] - r['p']).max())
        print('VALIDATE max |p - replay| = %.3e over %d edges (cutoff %.4f vs %.4f)' % (
            d, len(r['p']), cutoff, float(ref['cutoff'])), flush=True)
        return

    farm_pairs = sorted({pq for t, a_ in plan.items() if int(t) >= STAGE2 for pq in pairs_of(a_)})
    print('farm set: %d distinct pairs' % len(farm_pairs), flush=True)
    for F in c.F:
        fw = list(range(STAGE2 - F, STAGE2))
        full = build_plan(plan, fw, farm_pairs if F > 0 else [], c.rate)
        RH.CFG['inject']['test'] = full
        DetectorEncoder.load_new_data(model.gcns, loader, R.data_kwargs(times, 'test', 'All', s.mc))
        RH.CFG['inject']['test'] = {}
        data = model.gcns.module.data
        n = data.num_nodes
        for mode in c.modes:
            r = run_mode(step, data, h0c, cutoff, mode, tau0, cap, base, n, dev, c.w, c.ocap)
            row = summarize(r, cutoff, F, fw)
            row['mode'] = mode
            res['runs'].append(row)
            print('FARM', c.tag, 'F=%d' % F, mode, json.dumps(row), flush=True)
    fn = os.path.join(R.OUT_ROOT, c.tag, c.out + '.json')
    json.dump(res, open(fn, 'w'), indent=1)
    print('wrote', fn, flush=True)


if __name__ == '__main__':
    main()
