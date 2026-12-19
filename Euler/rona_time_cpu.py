'''
CPU inference cost per OpTC test window of ENTENTE-GCN and GMed-T (aggregation gmedn), without and with frozen
plug-in trust (and optionally with the cold-destination reliability): the time of the encoder + GRU + decoder
pass per window, the time of building the test snapshots (this is where the trust lookup happens) per window,
and the process working-set memory (current/peak) after the pass.  Extends rona_time.py (not modified).

    python Euler/rona_time_cpu.py --tags F_entente_gcn_s0 F_entente_gmedn_s0 --reps 5 --threads 4
Output: Exps/rona/inference_time_cpu_t<threads>.json
'''
import argparse
import json
import os
import sys
import time

import numpy as np
import psutil
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rona_attack as A  # noqa: E402
import rona_run as R  # noqa: E402
import loaders.rona_hooks as RH  # noqa: E402
import spinup  # noqa: E402
from models.euler_detector import DetectorEncoder  # noqa: E402
from loaders.tdata import TData  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tags', nargs='+', default=['F_entente_gcn_s0', 'F_entente_gmedn_s0'])
    ap.add_argument('--reps', type=int, default=5)
    ap.add_argument('--threads', type=int, default=4)
    c = ap.parse_args()
    torch.set_num_threads(c.threads)
    torch.backends.cudnn.enabled = False
    device = torch.device('cpu')
    proc = psutil.Process()
    out = {}
    for tag in c.tags:
        a, s, times, loader, model, h0 = A.load_model(tag, device)
        model.eval()
        n_par = sum(p.numel() for p in model.parameters())
        for trust in (False, True):
            RH.CFG.update(trust=trust, trust_mode='frozen')
            RH.CFG['inject']['val'] = {}
            RH.CFG['inject']['test'] = {}
            h, _ = spinup.get_cutoff(model, h0, times, {'val_nratio': 1}, s.fpweight, False, device, 'All', s.mc)
            loads = []
            for r in range(3):
                t0 = time.perf_counter()
                DetectorEncoder.load_new_data(model.gcns, loader, R.data_kwargs(times, 'test', 'All', s.mc))
                loads.append(time.perf_counter() - t0)
            data = model.gcns.module.data
            per, per_fwd = [], []
            for r in range(c.reps + 1):
                t0 = time.perf_counter()
                with torch.no_grad():
                    zs = model.forward(TData.TEST, h0=h.to(device), no_grad=True)
                    t1 = time.perf_counter()
                    for t in range(data.T):
                        model.gcns.decode(data.eis[t].to(device), zs[t], True)
                t2 = time.perf_counter()
                if r > 0:
                    per.append((t2 - t0) / data.T)
                    per_fwd.append((t1 - t0) / data.T)
            mi = proc.memory_info()
            key = '%s%s' % (tag, '+trust' if trust else '')
            out[key] = {'agg': a.agg, 'threads': c.threads, 'windows': int(data.T),
                        'edges_test': int(sum(e.size(1) for e in data.eis)), 'n_params': int(n_par),
                        'ms_per_window_total': 1e3 * float(np.mean(per)), 'ms_per_window_sd': 1e3 * float(np.std(per)),
                        'ms_per_window_encoder_gru': 1e3 * float(np.mean(per_fwd)),
                        'snapshot_build_ms_per_window': 1e3 * float(np.mean(loads[1:])) / data.T,
                        'rss_MB': mi.rss / 2**20, 'peak_wset_MB': getattr(mi, 'peak_wset', 0) / 2**20}
            print('TIME', key, json.dumps(out[key]), flush=True)
        del model
    with open(os.path.join(R.OUT_ROOT, 'inference_time_cpu_t%d_%s.json' % (c.threads, '_'.join(t.split('_')[2] for t in c.tags))), 'w') as f:
        json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()
