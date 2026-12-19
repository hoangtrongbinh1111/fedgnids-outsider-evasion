'''
Alert-level read-out of the LANL detectors at the deployed (validation) cutoff, CPU only.
Re-scores the LANL test period with a saved checkpoint (no training) and writes per-edge alert
statistics: false alerts per hour, precision, window-/pair-/host-level incident counts, TPR at
0.1% and 0.01% FPR.  --trust 1 evaluates with frozen plug-in trust (the "ours" column of the
LANL table, tau0 .1, cap 3); --trust 0 evaluates the model as trained (ENTENTE-GCN).

    python Euler/rona_lanl_alerts.py --tag L_entente_gcn_s0 --trust 0
    python Euler/rona_lanl_alerts.py --tag L_entente_gmedn_s0 --trust 1
Output: Exps/rona/<tag>/alerts_trust<trust>.json (+ alerts_trust<trust>.npz: flagged and malicious edges)
'''
import argparse, json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument('--tag', required=True)
ap.add_argument('--trust', type=int, default=0)
ap.add_argument('--threads', type=int, default=4)
c = ap.parse_args()
torch.set_num_threads(c.threads)
import rona_lanl
rona_lanl.patch()
import rona_attack as A
import rona_run as R
import spinup
from loaders import rona_hooks as RH
from loaders.tdata import TData
from models.euler_detector import DetectorEncoder

torch.backends.cudnn.enabled = False
device = torch.device('cpu')
t0 = time.time()
a, s, times, loader, model, h0 = A.load_model(c.tag, device)
if c.trust:
    RH.CFG.update(trust=True, trust_mode='frozen')
model.eval()
RH.CFG['inject']['val'] = {}
h0v, _ = spinup.get_cutoff(model, h0, times, {'val_nratio': 1}, s.fpweight, False, device, 'All', s.mc)
RH.CFG['inject']['test'] = {}
DetectorEncoder.load_new_data(model.gcns, loader, rona_lanl.data_kwargs(times, 'test', 'All', s.mc))
enc = model.gcns.module; enc.eval(); data = enc.data
model.rnn = model.rnn.to(device)
P, Y, TT, SS, DD = [], [], [], [], []
h = h0v.to(device)
chunk = rona_lanl.LC['chunk']
with torch.no_grad():
    for lo in range(0, data.T, chunk):
        hi = min(data.T, lo + chunk)
        g = enc.encode_range(TData.TEST, lo, hi)
        zs, h = model.rnn(g, h, include_h=True)
        for k, t in enumerate(range(lo, hi)):
            ei = data.eis[t]
            P.append(model.gcns.decode(ei.to(device), zs[k], True).cpu().numpy())
            Y.append((data.ys[t] > 0).numpy()); TT.append(np.full(ei.size(1), t, dtype=np.int32))
            SS.append(ei[0].numpy().astype(np.int32)); DD.append(ei[1].numpy().astype(np.int32))
        del g, zs
        print('chunk', lo, hi, 'of', data.T, '%.0fs' % (time.time() - t0), flush=True)
p, y, tt, ss, dd = map(np.concatenate, (P, Y, TT, SS, DD))
cut = float(model.cutoff)
flag = p <= cut
delta = rona_lanl.LC['delta']
hours = (rona_lanl.LC['te_end'] - rona_lanl.LC['te_start']) / 3600.0
nb, nm = int((~y).sum()), int(y.sum())
res = {'tag': c.tag, 'trust': c.trust, 'cutoff': cut, 'n_edges': int(len(y)), 'n_benign': nb, 'n_mal': nm,
       'test_hours': hours, 'n_windows': int(data.T), 'time_s': time.time() - t0}
fp, tp = int((flag & ~y).sum()), int((flag & y).sum())
res.update(FP=fp, TP=tp, FPR=fp / nb, TPR=tp / nm, SR=1 - tp / nm, precision=tp / max(tp + fp, 1),
           alerts=fp + tp, false_alerts_per_hour=fp / hours, alerts_per_hour=(fp + tp) / hours,
           false_alerts_per_window=fp / data.T)
# windows
fw = np.zeros(data.T, bool); mw = np.zeros(data.T, bool); fpw = np.zeros(data.T, bool)
np.logical_or.at(fw, tt[flag], True); np.logical_or.at(mw, tt[y], True); np.logical_or.at(fpw, tt[flag & ~y], True)
res.update(mal_windows=int(mw.sum()), mal_windows_detected=int((mw & np.isin(np.arange(data.T), tt[flag & y])).sum()),
           windows_with_any_alert=int(fw.sum()), windows_with_false_alert=int(fpw.sum()),
           alert_window_precision=float(mw[fw].mean()) if fw.any() else 0.0,
           false_alert_windows_per_hour=float(fpw.sum()) / hours)
NB = 1 << 20
key = ss.astype(np.int64) * NB + dd
mk = np.unique(key[y]); mk_det = np.unique(key[y & flag])
res.update(mal_pairs=int(len(mk)), mal_pairs_detected=int(len(mk_det)))
msrc = np.unique(ss[y]); msrc_det = np.unique(ss[y & flag])
res.update(mal_src_hosts=int(len(msrc)), mal_src_hosts_detected=int(len(msrc_det)))
mdst = np.unique(dd[y]); mdst_det = np.unique(dd[y & flag])
res.update(mal_dst_hosts=int(len(mdst)), mal_dst_hosts_detected=int(len(mdst_det)))
fk = np.unique(key[flag & ~y])
res.update(distinct_false_alert_pairs=int(len(fk)), distinct_false_alert_hosts=int(len(np.unique(np.concatenate([ss[flag & ~y], dd[flag & ~y]])))),
           distinct_alert_pairs_per_day=float(len(np.unique(key[flag]))) / (hours / 24))
# first detection of each malicious host-pair campaign (detection delay in windows after first malicious edge of the pair)
delays = []
for k in mk:
    sel = (key == k) & y
    t_first = tt[sel].min()
    sd = (key == k) & flag & y
    if sd.any():
        delays.append(int(tt[sd].min() - t_first))
res['pair_detect_delay_windows_median'] = float(np.median(delays)) if delays else None
# TPR at fixed benign FPR
for f in (1e-2, 1e-3, 1e-4):
    thr = np.quantile(p[~y], f)
    res['TPR@FPR%g' % f] = float((p[y] <= thr).mean())
    res['FP_per_hour@FPR%g' % f] = f * nb / hours
res['precision@FPR1e-3'] = float(((p[y] <= np.quantile(p[~y], 1e-3)).sum()) / ((p <= np.quantile(p[~y], 1e-3)).sum()))
# per-window alert-count distribution
cnt = np.bincount(tt[flag & ~y], minlength=data.T)
res['false_alerts_per_window_p50_p99_max'] = [float(np.percentile(cnt, 50)), float(np.percentile(cnt, 99)), int(cnt.max())]
out = os.path.join(R.OUT_ROOT, c.tag, 'alerts_trust%d' % c.trust)
json.dump(res, open(out + '.json', 'w'), indent=1)
np.savez_compressed(out + '.npz', t=tt[flag | y], src=ss[flag | y], dst=dd[flag | y], p=p[flag | y], y=y[flag | y])
print(json.dumps(res))
