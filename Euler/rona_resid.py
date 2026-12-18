'''Per-edge dump for residual-evasion diagnosis and pool scoring (inference only, additive).
Honours the same env as rona_attack_b (ENT_BUCKET, COLD_N0/GAMMA/MODE); trust cap via --cap (default 30), tau0 via --tau0.
usage (cwd ENTENTE): python Euler/rona_resid.py --tag T --plan P.pt|clean --fam K --out F.npz'''
import argparse, os, sys
os.environ.setdefault('ENT_BUCKET', '24'); os.environ.setdefault('CUDA_MODULE_LOADING', 'LAZY')
sys.path.insert(0, os.path.abspath('Euler'))
ap = argparse.ArgumentParser()
ap.add_argument('--tag', required=True); ap.add_argument('--plan', default='clean'); ap.add_argument('--fam', type=int, default=9)
ap.add_argument('--cap', type=int, default=30); ap.add_argument('--tau0', type=float, default=0.1); ap.add_argument('--out', required=True)
c = ap.parse_args()
sys.argv = [sys.argv[0]]
import numpy as np, torch
import rona_run as R
import rona_attack_b  # noqa  (patches load_model: cold trust etc.)
from loaders import rona_hooks as RH
from rona_lag import run_plan
from rona_attack import load_model
assert not os.path.exists(c.out)
R.set_seed(0); torch.backends.cudnn.enabled = False
dev = torch.device('cuda')
a, s, times, loader, model, h0 = load_model(c.tag, dev)
RH.CFG.update(trust=True, trust_mode='frozen', tau0=c.tau0, cap=c.cap, inject_familiar=(c.plan != 'clean'))
if c.plan != 'clean':
    RH.CFG['fam_count'] = c.fam
plan = None if c.plan == 'clean' else torch.load(c.plan, map_location='cpu')
d = run_plan(model, h0, times, s, loader, dev, plan)
data = model.gcns.module.data
n = int(data.num_nodes)
Hte = dict(RH.HISTORY['All']['train'] + RH.HISTORY['All']['val'])
keys = np.array(list(Hte.keys()), dtype=np.int64)
din = np.bincount(keys % n, minlength=n); dout = np.bincount(keys // n, minlength=n)
res = {k: d[k] for k in ('p0', 'y', 'inj')}
res['cutoff'] = d['cutoff'] if 'cutoff' in d else float(model.cutoff)
S, D, T, PC, TR, RHOD, RHOS, NID, NIS, EW = [], [], [], [], [], [], [], [], [], []
for t in range(data.T):
    ei = data.eis[t]; ew = data.ews[t].float(); tr = data.trust[t].float(); inj = data.injected[t].bool()
    w = ew * tr
    tot = torch.zeros(n).index_add_(0, ei[1], w) + 1.0
    iw = torch.zeros(n).index_add_(0, ei[1], w * inj.float())
    ic = torch.zeros(n).index_add_(0, ei[1], inj.float())
    rho = iw / tot
    S.append(ei[0].numpy()); D.append(ei[1].numpy()); T.append(np.full(ei.size(1), t))
    TR.append(tr.numpy()); EW.append(ew.numpy())
    RHOD.append(rho[ei[1]].numpy()); RHOS.append(rho[ei[0]].numpy())
    NID.append(ic[ei[1]].numpy()); NIS.append(ic[ei[0]].numpy())
    PC.append(data.hist_counts[t].numpy() if hasattr(data, 'hist_counts') else np.zeros(ei.size(1)))
cat = np.concatenate
res.update(src=cat(S), dst=cat(D), t=cat(T), trust=cat(TR), ew=cat(EW), rho_dst=cat(RHOD), rho_src=cat(RHOS),
           ninj_dst=cat(NID), ninj_src=cat(NIS), din_dst=din[cat(D)], din_src=din[cat(S)], dout_src=dout[cat(S)],
           pc=np.array([Hte.get(int(u) * n + int(v), 0) for u, v in zip(cat(S), cat(D))], dtype=np.int64))
np.savez_compressed(c.out, **res)
print('SAVED', c.out, len(res['p0']), int(res['inj'].sum()))
