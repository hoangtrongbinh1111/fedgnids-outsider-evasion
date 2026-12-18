'''Lagged-context scoring (test time only): edge of window t scored with node embeddings of window t-1 (and of t),
so that edges injected in window t cannot shape the context their own window's edges are scored with.
Dumps p0 (standard), plag (z_{t-1}), and pmin/pmax offline. usage as rona_ablate.py (no --q/--K).'''
import argparse, os, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rona_run as R, spinup
from loaders import rona_hooks as RH
from loaders.tdata import TData
from models.euler_detector import DetectorEncoder

def run_plan(model, h0_train, times, s, loader, device, plan):
    model.eval()
    RH.CFG['inject']['val'] = {}
    h0, _ = spinup.get_cutoff(model, h0_train, times, {'val_nratio': 1}, s.fpweight, False, device, 'All', s.mc)
    RH.CFG['inject']['test'] = plan or {}
    DetectorEncoder.load_new_data(model.gcns, loader, R.data_kwargs(times, 'test', 'All', s.mc))
    RH.CFG['inject']['test'] = {}
    data = model.gcns.module.data
    with torch.no_grad():
        zs = model.forward(TData.TEST, h0=h0.to(device), no_grad=True)
        dec = lambda t, z: model.gcns.decode(data.eis[t].to(device), z, True).cpu().numpy()
        p0 = np.concatenate([dec(t, zs[t]) for t in range(data.T)])
        pl = np.concatenate([dec(t, zs[t-1] if t > 0 else zs[t]) for t in range(data.T)])
    y = np.concatenate([(data.ys[t] > 0).numpy() for t in range(data.T)])
    inj = np.concatenate([data.injected[t].numpy() for t in range(data.T)])
    return {'p0': p0, 'plag': pl, 'y': y, 'inj': inj}

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True); ap.add_argument('--plans', nargs='+', default=['clean'])
    ap.add_argument('--tau0', type=float, default=0.1); ap.add_argument('--cap', type=int, default=30)
    ap.add_argument('--fam_count', type=int, default=9)
    c = ap.parse_args()
    R.set_seed(0); torch.backends.cudnn.enabled = False
    device = torch.device('cuda')
    from rona_attack import load_model
    a, s, times, loader, model, h0 = load_model(c.tag, device)
    RH.CFG.update(trust=True, trust_mode='frozen', tau0=c.tau0, cap=c.cap, inject_familiar=True, fam_count=c.fam_count)
    out = {}
    for pl in c.plans:
        plan = None if pl == 'clean' else torch.load(pl, map_location='cpu')
        out['clean' if pl == 'clean' else 'att'] = run_plan(model, h0, times, s, loader, device, plan)
    np.savez_compressed(os.path.join(R.OUT_ROOT, c.tag, 'lag.npz'), **{k + '_' + kk: v for k, d in out.items() for kk, v in d.items()})
    from sklearn.metrics import average_precision_score
    def met(p, y, f=0.01):
        cut = np.quantile(p[~y], f); return 100*float((p[y] > cut).mean()), float(average_precision_score(y, 1-p))
    for nm, fn in [('plain', lambda d: d['p0']), ('lag', lambda d: d['plag']), ('min', lambda d: np.minimum(d['p0'], d['plag'])), ('mean', lambda d: (d['p0']+d['plag'])/2)]:
        r = []
        for k in ('clean', 'att'):
            if k in out:
                d = out[k]; m = ~d['inj']; r.append(met(fn(d)[m], d['y'][m]))
        print('LAG', nm, json.dumps(r), flush=True)
