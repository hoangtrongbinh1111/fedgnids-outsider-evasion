'''Figure: conditions of the outsider attack (reachability dose-response and host protection), ENTENTE-GCN on OpTC.'''
import glob, json, os, re, collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = 'Exps/rona'
sr = lambda j, k: 100 * j[k]['SR']
dose = collections.defaultdict(list)
for f in glob.glob(R + '/F_entente_gcn_s[01]/attack_rf*_ms*.json'):
    m = re.search(r'attack_rf([\d.]+)_ms', f)
    j = json.load(open(f))
    if 'b1' in j:
        dose[float(m.group(1))].append(sr(j, 'b1'))
clean = np.mean([sr(json.load(open(R + '/F_entente_gcn_s%d/attack.json' % s)), 'clean') for s in (0, 1)])
full = np.mean([sr(json.load(open(R + '/F_entente_gcn_s%d/attack.json' % s)), 'b1') for s in (0, 1)])
ps = sorted(dose) + [1.0]
mean = [np.mean(dose[p]) for p in sorted(dose)] + [full]
lo = [np.min(dose[p]) for p in sorted(dose)] + [full]
hi = [np.max(dose[p]) for p in sorted(dose)] + [full]

pol = ['top 10', 'top 50', 'top 200', 'top 400', 'top 600']
fn = ['ptop10', 'ptop50', 'ptop200', 'ptop400', 'ptop600']
vals = np.array([[sr(json.load(open(R + '/F_entente_gcn_s%d/attack_%s.json' % (s, n))), 'b1') for s in range(3)] for n in fn])
orc = [sr(json.load(open(R + '/F_entente_gcn_s%d/attack_pmal.json' % s)), 'b1') for s in range(3)]
cl = [sr(json.load(open(R + '/F_entente_gcn_s%d/attack.json' % s)), 'clean') for s in range(3)]

plt.rcParams.update({'font.size': 7})
fig, ax = plt.subplots(2, 1, figsize=(3.5, 3.5))
a = ax[0]
a.fill_between(ps, lo, hi, color='#f4a261', alpha=.35, label='min to max over masks')
a.plot(ps, mean, 'o-', color='#e76f51', label='mean over masks')
a.axhline(clean, color='#2a9d8f', ls='--', label='no attack')
a.set_xlabel('share of host pairs the attacker can reach')
a.set_ylabel('missed malicious edges (%)')
a.set_title('(a) Reachability', fontsize=8)
a.set_ylim(0, 102)
a.legend(fontsize=6, loc='lower right')
b = ax[1]
x = np.arange(len(pol) + 1)
cols = ['#264653', '#e9c46a', '#e76f51']
w = .26
allv = np.vstack([vals, np.array(orc)[None]])
for s in range(3):
    b.bar(x + (s - 1) * w, allv[:, s], w, color=cols[s], label='seed %d' % s)
for s in range(3):
    b.hlines(cl[s], -.5, len(pol) + .5, color=cols[s], ls=':', lw=1)
b.set_xticks(x)
b.set_xticklabels(pol + ['28 victim'], fontsize=7)
b.set_ylabel('missed malicious edges (%)')
b.set_title('(b) Protected hosts (dotted: no attack)', fontsize=8)
b.set_ylim(0, 122)
b.legend(fontsize=6, loc='upper right', ncol=3)
plt.tight_layout()
plt.savefig('../paper/figures/fig_conditions.pdf')
plt.savefig('../paper/figures/fig_conditions.png', dpi=150)
