"""Job lists (Euler/rona_qrun.sh format) for the model-free baseline and the centralized detectors.

modelfree: model-free covering-edge baseline (--random 1), uniform over all hosts or over the endpoints
        of the window's malicious edges, on the federated detectors
        (four-silo partition, silo 3 view, seeds 0-4; main OpTC setting, seeds 0-9).
central:   centralized (pooled-data) detectors on the four-silo partition, seeds 0-2, attacked and
        replayed in silo 3's view and replayed clean in every silo, to separate federation from data volume.
"""
import os

AGGS = (('gcn', ''), ('gmedn', '_ptfrozen'))
ATK = 'Euler/rona_attack.py'
REP = 'Euler/rona_replay.py'


def pt(pre):
    return ' --plugin_trust frozen' if pre else ''


lane_m = ['# model-free baseline']
for setting, seeds, client in (('F_sub', range(5), '3'), ('F_entente', range(10), None)):
    for s in seeds:
        for agg, pre in AGGS:
            tag = '%s_%s_s%d' % (setting, agg, s)
            csuf = '_c' + client if client else ''
            carg = ' --client ' + client if client else ''
            for cand, cs in (('all', ''), ('endpoints', '_candendpoints')):
                out = 'attack%s%s%s_rand.json' % (pre, csuf, cs)
                lane_m.append('job %s %s log_rand%s%s.txt %s --tag %s%s%s --budgets 1 10 --random 1 --cand %s'
                              % (tag, out, csuf, cs, ATK, tag, pt(pre), carg, cand))

lane_c = ['# centralized detectors on the four-silo partition']
for s in range(3):
    for agg, pre in AGGS:
        tag = 'C_sub_%s_s%d' % (agg, s)
        lane_c.append('train %s Euler/rona_run.py --fed None --K 4 --cluster_fname optc_subnet.json --fedT 30 '
                      '--agg %s --seed %d' % (tag, agg, s))
for s in range(3):
    for agg, pre in AGGS:
        tag = 'C_sub_%s_s%d' % (agg, s)
        lane_c.append('job %s attack%s_c3.json log_attack%s_c3.txt %s --tag %s%s --client 3 --budgets 1 10'
                      % (tag, pre, pre, ATK, tag, pt(pre)))
        plans = ' '.join('Exps/rona/%s/plan_b%d%s_c3.pt' % (tag, b, pre) for b in (1, 10))
        lane_c.append('job %s replay_c3_plan_b10%s_c3.npz replay_c3.log %s --tag %s%s --client 3 --prefix replay_c3 '
                      '--cpu 0 --plans clean %s' % (tag, pre, REP, tag, pt(pre), plans))
        for k in (0, 1, 2):
            lane_c.append('job %s replay_c%d_clean.npz replay_c%d.log %s --tag %s%s --client %d --prefix replay_c%d '
                          '--cpu 0 --plans clean' % (tag, k, k, REP, tag, pt(pre), k, k))

for name, lines in (('modelfree', lane_m), ('central', lane_c)):
    with open('Exps/queue_%s.txt' % name, 'w', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')
    print(name, len(lines) - 1, 'lines')
