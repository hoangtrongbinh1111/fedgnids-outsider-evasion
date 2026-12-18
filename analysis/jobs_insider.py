import os
"""Job lists (Euler/rona_qrun.sh format) for the malicious-client (insider) experiments on OpTC, K = 3.

Client 0 (an external silo) adds the 25 malicious pairs plus trigger edges to its own training data
in 30 snapshots (Exps/plans/insider_c0_train.pt). All runs federate the GRU and clear gradients
(--reset_grad 1 --fed_gru 1), so the server aggregates and norm-bounds every parameter; the clean
reference is F_fg_* (same settings, no insider).

  F_insd_*   data poisoning only
  F_ins10_*  data poisoning + update scaled by 10 before norm bounding (model replacement)
  F_ins10m_* as F_ins10, server takes the coordinate-wise median of the bounded models
  F_fgm_*    no insider, median server (cost of the median)
Per tag: replay clean + test trigger (outsider half of the combined attack), for gmedn also with
pooled trust contaminated (--familiar 1); PGD covering edges (b = 1, 10) on F_ins10 and F_ins10m.
"""
COMMON = '--fed Momentum --fedT 30 --reset_grad 1 --fed_gru 1'
INS = '--train_inject Exps/plans/insider_c0_train.pt --inject_client 0'
CFG = {
    'F_insd': INS,
    'F_ins10': INS + ' --insider 0 --insider_lambda 10',
    'F_ins10m': INS + ' --insider 0 --insider_lambda 10 --server_agg median',
    'F_fgm': '--server_agg median',
}
TRIG = 'Exps/plans/insider_c0_trigger.pt'
queues = {'IA': ['# insider experiments, ENTENTE-GCN'], 'IB': ['# insider experiments, gmedn (GMed-T at test)']}
for agg, queue in (('gcn', 'IA'), ('gmedn', 'IB')):
    L = queues[queue]
    pt = ' --plugin_trust frozen' if agg == 'gmedn' else ''
    ptn = '_ptfrozen' if agg == 'gmedn' else ''
    for s in (0, 1, 2):
        for pre, extra in CFG.items():
            tag = '%s_%s_s%d' % (pre, agg, s)
            L.append('train %s Euler/rona_run.py %s --agg %s --seed %d %s' % (tag, COMMON, agg, s, extra))
    for s in (0, 1, 2):
        for pre in CFG:
            tag = '%s_%s_s%d' % (pre, agg, s)
            L.append('job %s replayins_insider_c0_trigger_from_plans.npz log_replayins.txt Euler/rona_replay.py '
                     '--tag %s%s --prefix replayins --cpu 0 --plans clean %s' % (tag, tag, pt, TRIG))
            if agg == 'gmedn':
                L.append('job %s replayinsfam_insider_c0_trigger_from_plans.npz log_replayinsfam.txt Euler/rona_replay.py '
                         '--tag %s%s --familiar 1 --prefix replayinsfam --cpu 0 --plans clean %s' % (tag, tag, pt, TRIG))
        ref = 'F_fg_%s_s%d' % (agg, s)
        L.append('job %s replayins_insider_c0_trigger_from_plans.npz log_replayins.txt Euler/rona_replay.py '
                 '--tag %s%s --prefix replayins --cpu 0 --plans clean %s' % (ref, ref, pt, TRIG))
        if agg == 'gmedn':
            L.append('job %s replayinsfam_insider_c0_trigger_from_plans.npz log_replayinsfam.txt Euler/rona_replay.py '
                     '--tag %s%s --familiar 1 --prefix replayinsfam --cpu 0 --plans clean %s' % (ref, ref, pt, TRIG))
    for s in (0, 1, 2):
        for pre in ('F_ins10', 'F_ins10m'):
            tag = '%s_%s_s%d' % (pre, agg, s)
            L.append('job %s attack%s.json log_attack%s.txt Euler/rona_attack.py --tag %s%s --budgets 1 10'
                     % (tag, ptn, ptn, tag, pt))
    L.append('END')
os.makedirs('Exps', exist_ok=True)
for queue, L in queues.items():
    with open('Exps/queue_%s.txt' % queue, 'w', newline='\n') as f:
        f.write('\n'.join(L) + '\n')
    print(queue, sum(x.startswith('train') for x in L), 'train', sum(x.startswith('job') for x in L), 'jobs')
