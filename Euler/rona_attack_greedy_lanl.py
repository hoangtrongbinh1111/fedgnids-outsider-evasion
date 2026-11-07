'''
LANL entry point of the gradient-free covering-edge attack (same CLI as rona_attack_greedy.py). The
model is loaded from ./Exps/rona/<tag>/ckpt.pt written by rona_run_lanl.py; the LANL windows/cluster
file are restored from the checkpoint (--lanl_cfg).

    python Euler/rona_attack_greedy_lanl.py --tag L_entente_gmedn_s0 --plugin_trust frozen --control reached --budgets 1 10 --cpu 0
'''
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rona_lanl

rona_lanl.patch()
import rona_attack_greedy as G

if __name__ == '__main__':
    sys.argv = [sys.argv[0]] + rona_lanl.prefix_tag(sys.argv[1:])
    G.main()
