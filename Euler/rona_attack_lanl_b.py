'''LANL entry point with test-time --tau0/--cap overrides of the history trust (see rona_attack_b.py);
ENT_BUCKET (env) switches the familiarity count to distinct time buckets (probation trust).'''
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rona_lanl

rona_lanl.patch()
import rona_attack as A
from loaders import rona_hooks as RH

pre = argparse.ArgumentParser(add_help=False)
pre.add_argument('--tau0', type=float, default=None)
pre.add_argument('--cap', type=int, default=None)
OVR, rest = pre.parse_known_args(sys.argv[1:])
_load = A.load_model


def load_model(*a, **k):
    out = _load(*a, **k)
    if OVR.tau0 is not None:
        RH.CFG['tau0'] = OVR.tau0
    if OVR.cap is not None:
        RH.CFG['cap'] = OVR.cap
    return out


A.load_model = load_model
if __name__ == '__main__':
    sys.argv = [sys.argv[0]] + rona_lanl.prefix_tag(rest)
    A.main()
