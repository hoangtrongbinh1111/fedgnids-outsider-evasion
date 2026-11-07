"""Numbers for the paragraph on training sensitivity (seeds 0-4).
Changes: rg = cleared gradients (seeds 0-2), fg = cleared gradients + federated GRU, ew = alternative
weights (seeds 0-4), main = F_entente_* runs. SR/AP from the attack JSONs, TPR from replays."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summary_core as S  # noqa: E402

print('\n\n######## sensitivity')
CH = [('main', 'F_entente_%s_s%d'), ('rg', 'F_rg_%s_s%d'), ('fg', 'F_fg_%s_s%d'), ('ew', 'F_ew_%s_s%d')]


def get(tag, name, key, field):
    d = S.js(tag, name)
    return d[key][field] if d and key in d else None


for seeds in (range(3), range(5)):
    print('\n==== seeds %s' % list(seeds))
    for ch, pat in CH:
        g = [pat % ('gcn', s) for s in seeds]
        m = [pat % ('gmedn', s) for s in seeds]
        if any(S.js(t, 'attack.json') is None for t in g) or any(S.js(t, 'attack_ptfrozen.json') is None for t in m):
            print('%-5s incomplete' % ch)
            continue
        f = lambda ts, n, k, fl: [get(t, n, k, fl) for t in ts]
        gsr = 100 * np.array(f(g, 'attack.json', 'b10', 'SR'))
        msr = 100 * np.array(f(m, 'attack_ptfrozen.json', 'b10', 'SR'))
        gc = 100 * np.array(f(g, 'attack.json', 'clean', 'SR'))
        mc = 100 * np.array(f(m, 'attack_ptfrozen.json', 'clean', 'SR'))
        gap = np.array(f(g, 'attack.json', 'clean', 'AP'))
        map_ = np.array(f(m, 'attack_ptfrozen.json', 'clean', 'AP'))
        mapa = np.array(f(m, 'attack_ptfrozen.json', 'b10', 'AP'))
        rg = [S.rep(t, 'replay_plan_b10') for t in g]
        rm = [S.rep(t, 'replaypt_plan_b10_ptfrozen') for t in m]
        print('%-5s GCN b10 %.1f clean %.1f AP %.3f | GMed-T b10 %.1f clean %.1f AP %.3f AP@b10 %.3f | min gap %.1f' % (
            ch, gsr.mean(), gc.mean(), gap.mean(), msr.mean(), mc.mean(), map_.mean(), mapa.mean(), (gsr - msr).min()))
        print('      GMed-T b10 per seed', np.round(msr, 1), ' clean miss per seed', np.round(mc, 1))
        if all(rg) and all(rm):
            print('      GCN TPR@.1%% %.2f..%.2f  @1%% %.2f..%.2f | GMed-T TPR@.1%% mean %.2f per seed %s  @1%% %.2f..%.2f | GMed-T more at both FPRs on %d/%d' % (
                min(r['t1'] for r in rg), max(r['t1'] for r in rg), min(r['t10'] for r in rg), max(r['t10'] for r in rg),
                np.mean([r['t1'] for r in rm]), [round(r['t1'], 2) for r in rm],
                min(r['t10'] for r in rm), max(r['t10'] for r in rm),
                sum(a['t1'] > b['t1'] and a['t10'] > b['t10'] for a, b in zip(rm, rg)), len(rm)))
        else:
            print('      replays missing: GCN %d, GMed-T %d' % (sum(r is None for r in rg), sum(r is None for r in rm)))
