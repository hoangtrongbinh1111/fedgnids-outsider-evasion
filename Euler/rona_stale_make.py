'''
Build checkpoints of a federated run after earlier rounds, for replaying plans on stale models.

Training with  STALE_DIR=<dir> STALE_ROUNDS=1,3,5,10  writes <dir>/round<r>.pt (global model and
its test-time hidden state after round r). This script turns every such file into a tag of its own,
<tag>_r<r>, with the arguments of the finished run, so that rona_replay.py can load it:

    python Euler/rona_stale_make.py --tag F_entente_gcn_s0_st
    python Euler/rona_replay.py --tag F_entente_gcn_s0_st_r5 --prefix stale --plans clean <plan.pt>
'''
import argparse
import os
import shutil

import torch

ap = argparse.ArgumentParser()
ap.add_argument('--tag', required=True)
ap.add_argument('--root', default='Exps/rona')
c = ap.parse_args()
base = os.path.join(c.root, c.tag)
ck = torch.load(os.path.join(base, 'ckpt.pt'), map_location='cpu')
d = os.path.join(base, 'stale')
for f in sorted(os.listdir(d)):
    if not (f.startswith('round') and f.endswith('.pt')):
        continue
    r = torch.load(os.path.join(d, f), map_location='cpu')
    out = os.path.join(c.root, '%s_r%d' % (c.tag, r['round']))
    os.makedirs(out, exist_ok=True)
    args = dict(ck['args'])
    args['tag'] = os.path.basename(out)
    torch.save({'state': r['state'], 'h0': r['h0'], 'args': args}, os.path.join(out, 'ckpt.pt'))
    print('wrote', out)
