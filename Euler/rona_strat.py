'''Per-edge scores + attack-independent topology features for stratified calibration (inference only).
Dumps, for validation and for the clean / attacked test graphs, per-edge p, y, inj, window, src, dst and the frozen-history
features: destination history in-degree (distinct history sources), source history out-degree, real pair history count.
Validation features use the TRAIN history, test features use TRAIN+VAL history (the history the detector really has).
usage (cwd ENTENTE): python Euler/rona_strat.py TAG OUT.npz plan1.pt:fam_count ...'''
import os, sys
os.environ.setdefault('ENT_BUCKET', '24'); os.environ.setdefault('CUDA_MODULE_LOADING', 'LAZY')
sys.path.insert(0, os.path.abspath('Euler'))
import numpy as np, torch
import rona_run as R
import spinup
from loaders import rona_hooks as RH
from loaders.tdata import TData
from models.euler_detector import DetectorEncoder
from rona_ablate import run_plan
from rona_attack import load_model

tag, out = sys.argv[1], sys.argv[2]
assert not os.path.exists(out)
R.set_seed(0); torch.backends.cudnn.enabled = False
dev = torch.device('cuda')
a, s, times, loader, model, h0 = load_model(tag, dev)
RH.CFG.update(trust=True, trust_mode='frozen', tau0=0.1, cap=int(os.environ.get('CAP', '30')))
res = {}


def feats(H, n):
    keys = np.array(list(H.keys()), dtype=np.int64)
    u, v = keys // n, keys % n
    din = np.bincount(v, minlength=n); dout = np.bincount(u, minlength=n)
    return H, din, dout


def add(name, src, dst, n, H, din, dout):
    res[name + '__src'] = src; res[name + '__dst'] = dst
    res[name + '__din'] = din[dst]; res[name + '__dout'] = dout[src]
    res[name + '__pc'] = np.array([H.get(int(u) * n + int(v), 0) for u, v in zip(src, dst)], dtype=np.int64)


# ---- validation scores (same pass as spinup.get_cutoff, but every edge is decoded)
RH.CFG['inject']['val'] = {}; RH.CFG['inject_familiar'] = False
model.eval()
h0v, _ = spinup.get_cutoff(model, h0, times, {'val_nratio': 1}, s.fpweight, False, dev, 'All', s.mc)
data = model.gcns.module.data
n = int(data.num_nodes)
with torch.no_grad():
    zs = DetectorEncoder.forward(model.gcns.module, TData.ALL, True).to(dev)
    zs, _ = model.rnn(zs, h0.to(dev), include_h=True)
    pv = np.concatenate([model.gcns.decode(data.eis[t].to(dev), zs[t], True).cpu().numpy() for t in range(data.T)])
res['val__p'] = pv
res['val__y'] = np.zeros(len(pv), dtype=bool)   # validation windows carry no labels (benign by construction)
res['val__t'] = np.concatenate([np.full(data.eis[t].size(1), t) for t in range(data.T)])
Htr = dict(RH.HISTORY['All']['train'])
add('val', np.concatenate([data.eis[t][0].numpy() for t in range(data.T)]),
    np.concatenate([data.eis[t][1].numpy() for t in range(data.T)]), n, *feats(Htr, n))
print('val done', len(pv), 0, flush=True)
Hte = dict(RH.HISTORY['All']['train'] + RH.HISTORY['All']['val'])
FT = feats(Hte, n)


def one(name, plan, fam):
    RH.CFG.update(inject_familiar=bool(fam))
    if fam: RH.CFG['fam_count'] = fam
    r = run_plan(model, h0, times, s, loader, dev, plan, 0.7, 0, 777)
    d = model.gcns.module.data
    for k in ('p0', 'y', 'inj', 't'):
        res[name + '__' + ('p' if k == 'p0' else k)] = np.asarray(r[k])
    add(name, np.concatenate([d.eis[t][0].numpy() for t in range(d.T)]),
        np.concatenate([d.eis[t][1].numpy() for t in range(d.T)]), n, *FT)
    print('done', name, len(r['y']), int(r['inj'].sum()), flush=True)


one('clean', None, 0)
for arg in sys.argv[3:]:
    pth, fam = arg.rsplit(':', 1)
    one(os.path.splitext(os.path.basename(pth))[0].replace('plan_', '').split('_ptfrozen')[0] + '_k' + fam,
        torch.load(pth, map_location='cpu'), int(fam))
np.savez_compressed(out, **res)
print('SAVED', out)
