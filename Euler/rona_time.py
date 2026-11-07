'''
Inference cost of the deployed detector on the OpTC test period (480 windows): time of the
encoder + GRU + decoder pass per window, averaged over repeated runs, and the time of building
the test snapshots with and without plug-in trust (the trust lookup happens there).

    python Euler/rona_time.py --tags F_entente_gcn_s0 F_entente_gmedn_s0 --reps 5
'''
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rona_attack as A  # noqa: E402
import rona_run as R  # noqa: E402
import loaders.rona_hooks as RH  # noqa: E402
import spinup  # noqa: E402
from models.euler_detector import DetectorEncoder  # noqa: E402
from loaders.tdata import TData  # noqa: E402


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize()


def load_test(model, times, s, loader):
    t0 = time.perf_counter()
    DetectorEncoder.load_new_data(model.gcns, loader, R.data_kwargs(times, 'test', 'All', s.mc))
    return time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tags', nargs='+', default=['F_entente_gcn_s0', 'F_entente_gmedn_s0'])
    ap.add_argument('--reps', type=int, default=5)
    ap.add_argument('--cpu', type=int, default=0)
    c = ap.parse_args()
    device = torch.device('cpu') if c.cpu else torch.device('cuda')
    out = {}
    for tag in c.tags:
        a, s, times, loader, model, h0 = A.load_model(tag, device)
        model.eval()
        for trust in (False, True):
            RH.CFG.update(trust=trust, trust_mode='frozen')
            RH.CFG['inject']['val'] = {}
            RH.CFG['inject']['test'] = {}
            h, _ = spinup.get_cutoff(model, h0, times, {'val_nratio': 1}, s.fpweight, False, device, 'All', s.mc)
            load_s = load_test(model, times, s, loader)
            data = model.gcns.module.data
            per = []
            for r in range(c.reps + 1):
                sync(device)
                t0 = time.perf_counter()
                with torch.no_grad():
                    zs = model.forward(TData.TEST, h0=h.to(device), no_grad=True)
                    for t in range(data.T):
                        model.gcns.decode(data.eis[t].to(device), zs[t], True)
                sync(device)
                if r > 0:                                   # first run is warm-up
                    per.append((time.perf_counter() - t0) / data.T)
            key = '%s%s' % (tag, '+trust' if trust else '')
            out[key] = {'agg': a.agg, 'windows': int(data.T), 'ms_per_window_mean': 1e3 * float(np.mean(per)),
                        'ms_per_window_std': 1e3 * float(np.std(per)), 'load_test_s': load_s,
                        'device': device.type}
            print('TIME', key, json.dumps(out[key]))
    with open(os.path.join(R.OUT_ROOT, 'inference_time_%s.json' % device.type), 'w') as f:
        json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()
