"""CPU smoke test of loaders/load_lanl.py. Run from D:/entente/ENTENTE:
   python Euler/lanl_smoke.py [fl_lanl_dir] [cluster_json] [client]
Loads a handful of snapshots for one client; prints T, #edges, #malicious."""
import sys, time
sys.path.insert(0, '.'); sys.path.insert(0, './Euler')
import torch
torch.set_num_threads(4)
import loaders.load_lanl as L
L.LANL_FOLDER = sys.argv[1] if len(sys.argv) > 1 else './data/fl_lanl/'
cl = sys.argv[2] if len(sys.argv) > 2 else './data/lanl_3_3.json'
client = sys.argv[3] if len(sys.argv) > 3 else '2'
mc = L.load_lanl_clusters(cl)
print('mapped nodes', len(mc), 'clusters', sorted(set(mc.values())))
t = time.time()
# 6 snapshots (1800 s) covering the first redteam events
d = L.load_lanl_dist(start=L.DATE_OF_EVIL_LANL - 1800, end=L.DATE_OF_EVIL_LANL + 1800 * 6, delta=1800,
                     is_test=True, client=client, mc=mc)
print('client', client, 'T', d.T, 'edges/snap', [int(e.size(1)) for e in d.eis],
      'total', sum(int(e.size(1)) for e in d.eis), 'malicious', int(sum(y.sum() for y in d.ys)),
      'x', tuple(d.xs.shape), 'time %.1fs' % (time.time() - t))
