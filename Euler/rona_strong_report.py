'''Collect strong-PGD and stealth-sweep results for GMed-T into strong_attack.md (read-only on runs).'''
import json, os, datetime
R = 'Exps/rona/F_entente_gmedn_s%d/'
if not os.path.exists(R % 0):
    R = 'D:/entente/ENTENTE/Exps/rona/F_entente_gmedn_s%d/'
def ld(p):
    return json.load(open(p)) if os.path.exists(p) else None
L = ['# Stronger attacks against GMed-T (generated %s)\n' % datetime.date.today(),
     'Miss rate = SR (% malicious edges below the default validation cutoff, as in the paper). Tags F_entente_gmedn_s<seed>, --plugin_trust frozen, ENT_BUCKET unset (as for the headline runs; clean SR reproduces the headline).\n',
     '## 1. Strong PGD (200 steps, 3 restarts: zero init + 2 random, 20 samples each; Euler/rona_attack_strong.py) at b=10\n',
     '| seed | clean | PGD 60 | greedy | strong PGD | max of 3 | strong - max(PGD,greedy) |', '|---|---|---|---|---|---|---|']
for s in (5, 8, 9, 6, 0, 4):
    d = ld(R % s + 'attack_ptfrozen.json'); g = ld(R % s + 'attack_ptfrozen_greedy_b10.json'); st = ld(R % s + 'attack_ptfrozen_strong200r3.json')
    if not (d and g):
        continue
    p, gr = d['b10']['SR'] * 100, g['b10']['SR'] * 100
    if st:
        x = st['b10']['SR'] * 100
        L.append('| %d | %.1f | %.1f | %.1f | %.1f | %.1f | %+.1f |' % (s, d['clean']['SR'] * 100, p, gr, x, max(p, gr, x), x - max(p, gr)))
    else:
        L.append('| %d | %.1f | %.1f | %.1f | not run | - | - |' % (s, d['clean']['SR'] * 100, p, gr))
L += ['', '## 2. Stealth sweep on seeds 0-4 (PGD 60 steps, b=5 and b=10)\n',
      'inj = injected edges, flag = share of injected edges flagged, SRst = miss rate in windows with no flagged covering edge (as defined in the paper). CAVEAT: windows in which the optimiser injected nothing count as "no flagged covering edge", so SRst contains clean misses (e.g. seeds 0 and 4) and is not evidence of stealthy evasion when inj is only 5-7 edges.\n',
      '| seed | lambda | margin | b | miss | inj | flag | SRst |', '|---|---|---|---|---|---|---|---|']
for s in range(5):
    for lam, mg in [(0.01, 0), (0.1, 0), (1, 0), (10, 0), (0.1, 1), (1, 1)]:
        f = ld(R % s + 'attack_ptfrozen_s%g_m%g_sw.json' % (lam, mg))
        if lam == 0.1 and mg == 0 and f is None:
            f = ld(R % s + 'attack_ptfrozen_s0.1_m0.json')   # earlier run, same settings
        if not f:
            continue
        for b in ('b5', 'b10'):
            r = f[b]
            L.append('| %d | %g | %g | %s | %.1f | %d | %.3f | %.1f |' % (s, lam, mg, b[1:], r['SR'] * 100, r['n_injected'], r['inj_flag_rate'], r['SR_stealthy'] * 100))
open('strong_attack.md', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
