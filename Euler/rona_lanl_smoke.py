'''
CPU smoke test of the LANL RoNA pipeline on a tiny window (run from D:/entente/ENTENTE):
  1 FL round of rona_run_lanl (5 train / 3 val / 10 test snapshots, test contains redteam edges),
  chunked == unchunked check, 1 attack budget with 2 PGD steps.
    python Euler/rona_lanl_smoke.py [tag] [--skip_attack]
Uses the CPU only. Prints wall time per stage and peak working set / commit.
'''
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
torch.set_num_threads(4)
import rona_lanl

R = rona_lanl.patch()
import psutil
import rona_attack as A
from loaders import rona_hooks as RH

tag = next((x for x in sys.argv[1:] if not x.startswith('--')), 'L_smoke')
proc = psutil.Process()
T0 = time.time()


def peak():
    m = proc.memory_info()
    return 'peak_ws=%.2f GB peak_commit=%.2f GB' % (getattr(m, 'peak_wset', 0) / 2**30, getattr(m, 'peak_pagefile', 0) / 2**30)


def stage(name, t):
    print('STAGE %-28s %6.1fs   %s' % (name, time.time() - t, peak()), flush=True)


LANL = ['--lanl_tr_end', '14400', '--lanl_val', '5400', '--lanl_te_start', '150885',
        '--lanl_te_end', '168885', '--lanl_chunk', '4', '--lanl_cache', './data/rona_cache_lanl_smoke/']
if '--scale' in sys.argv:   # full-size training period, 100 test snapshots: timing probe for the cost estimate
    tag = 'L_scale' if tag == 'L_smoke' else tag
    LANL = ['--lanl_te_end', str(150885 + 1800 * 100), '--lanl_chunk', '50',
            '--lanl_cache', './data/rona_cache_lanl_scale/']
os.makedirs('./Exps/rona/' + tag, exist_ok=True)

# ---- 1: train 1 FL round + chunked evaluation
t = time.time()
sys.argv = ['rona_run_lanl.py', '--fed', 'Momentum', '--agg', 'gmedn', '--trust', '1', '--fedT', '1',
            '--cpu', '1', '--threads', '4', '--tag', tag] + LANL
R.main()
stage('train(1 round)+eval', t)

# ---- 2: chunked == unchunked (original rona_run.evaluate = all snapshots at once)
t = time.time()
a, s, times, loader, model, h0 = A.load_model(tag, torch.device('cpu'))
np.random.seed(0)
r_chunk, raw_c = rona_lanl.evaluate(model, h0, times, s, loader, torch.device('cpu'), return_raw=True, chunk=3)
np.random.seed(0)
r_full, raw_f = rona_lanl._ORIG['evaluate'](model, h0, times, s, loader, torch.device('cpu'), return_raw=True)
dp = float(np.abs(raw_c['p'] - raw_f['p']).max())
dm = max(abs(r_chunk[k] - r_full[k]) for k in ('AP', 'AUC', 'cutoff', 'TPR', 'FPR', 'SR', 'mal_score_mean'))
print('CHUNK_CHECK n_edges', len(raw_c['p']), 'n_mal', int(raw_c['y'].sum()), 'max|dp|=%.2e max|dmetric|=%.2e' % (dp, dm))
assert dp < 1e-5 and dm < 1e-5, 'chunked evaluation differs'
print('CLEAN', {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r_chunk.items()})
stage('chunk check', t)

# ---- 3: attack, 1 budget, 2 PGD steps
if '--skip_attack' not in sys.argv:
    t = time.time()
    sys.argv = ['rona_attack_lanl.py', '--tag', tag, '--budgets', '1', '--steps', '2', '--cpu', '1', '--threads', '4']
    A.main()
    stage('attack(b=1, 2 steps)', t)
print('TOTAL %.1fs  %s' % (time.time() - T0, peak()))
