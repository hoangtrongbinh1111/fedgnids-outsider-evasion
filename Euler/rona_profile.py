'''Profile one local training step (forward + loss + backward) of one client.'''
import cProfile
import pstats
import sys
import time

import torch

sys.path.insert(0, './Euler')
import rona_run as R
from loaders.tdata import TData
from models.embedders import detector_rgcn_rref
from models.euler_detector import DetectorRecurrent
from models.recurrent import GRU

a = R.get_args(sys.argv[1:] + ['--tag', 'profile'])
device = R.pick_device(a)
s, times, loader, tr_args = R.build_env(a)
rrefs = detector_rgcn_rref(loader, R.data_kwargs(times, 'train', '2', s.mc, device), a.hidden, a.hidden)
model = DetectorRecurrent(GRU(a.hidden, a.hidden, a.zdim), rrefs, device).to(device)


def step():
    zs = model.forward(TData.TRAIN)
    loss = model.loss_fn(zs, TData.TRAIN, nratio=1, device=device, encoder_name='GCN')
    loss.backward()
    if device.type == 'cuda':
        torch.cuda.synchronize()


step()
t0 = time.time()
pr = cProfile.Profile()
pr.enable()
step()
pr.disable()
print('step time %.2fs' % (time.time() - t0))
if device.type == 'cuda':
    print('peak GPU MB %.0f' % (torch.cuda.max_memory_allocated() / 2**20))
pstats.Stats(pr).sort_stats('cumulative').print_stats(18)
