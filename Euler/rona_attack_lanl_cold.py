'''LANL entry point = rona_attack_lanl_b + destination-reliability (cold-host) trust (COLD_N0/COLD_GAMMA/COLD_MODE env,
see cold_trust.py). COLD_DUMP=<file.npy> also saves the history in-degree vector. Test time only.'''
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rona_attack_lanl_b as B   # noqa: E402  (patches LANL, parses --tau0/--cap, rewrites argv)
import rona_attack as A          # noqa: E402

_lm = A.load_model


def load_model(*a, **k):
    out = _lm(*a, **k)
    if os.environ.get('COLD_N0'):
        import numpy as np
        import cold_trust
        m = cold_trust.install(n0=float(os.environ['COLD_N0']), gamma=float(os.environ.get('COLD_GAMMA', '1')),
                               mode=os.environ.get('COLD_MODE', 'a'))
        if os.environ.get('COLD_DUMP'):
            _b = m._build

            def b(n):
                ok = _b(n)
                if ok:
                    np.save(os.environ['COLD_DUMP'], m.indeg)
                return ok
            m._build = b
    return out


A.load_model = load_model
if __name__ == '__main__':
    sys.argv = [sys.argv[0]] + B.rona_lanl.prefix_tag(B.rest)
    A.main()
