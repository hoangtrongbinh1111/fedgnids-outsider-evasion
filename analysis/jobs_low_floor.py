"""Job list (Euler/rona_qrun.sh format): GMed-T with plug-in trust at tau0 = 0.01.
Mirrors the GCN + trust tau0 = 0.01 runs on F_entente_gmedn_s0..9: PGD (light, heavy),
gradient-free (light, heavy) at b = 10, and the replays that give TPR at fixed FPR."""
T = 'F_entente_gmedn_s%d'
P = 'Exps/rona/%s/%s'
L = ['# GMed-T at tau0 = 0.01']
seeds = range(10)
for s in seeds:  # PGD, light covering edges
    t = T % s
    L.append('job %s attack_ptfrozen_t0.01_c3.json log_attack_t0.01.txt Euler/rona_attack_b.py --tag %s '
             '--plugin_trust frozen --tau0 0.01 --cap 3 --budgets 1 10 --cpu 0' % (t, t))
    L.append('job %s replayt0.01_plan_b10_ptfrozen_t0.01_c3.npz log_replay_t0.01.txt Euler/rona_replay.py --tag %s '
             '--plugin_trust frozen --tau0 0.01 --cap 3 --prefix replayt0.01 --cpu 0 --plans clean %s %s'
             % (t, t, P % (t, 'plan_b1_ptfrozen_t0.01_c3.pt'), P % (t, 'plan_b10_ptfrozen_t0.01_c3.pt')))
for s in seeds:  # PGD, heavy covering edges
    t = T % s
    L.append('job %s attack_ptfrozen_ew1_t0.01_c3.json log_attack_ew1_t0.01.txt Euler/rona_attack_b.py --tag %s '
             '--plugin_trust frozen --tau0 0.01 --cap 3 --inject_ew 1 --budgets 1 10 --cpu 0' % (t, t))
    L.append('job %s replayew1t0.01_plan_b10_ptfrozen_ew1_t0.01_c3.npz log_replayew1t0.01.txt Euler/rona_replay.py '
             '--tag %s --plugin_trust frozen --tau0 0.01 --cap 3 --inject_ew 1 --prefix replayew1t0.01 --cpu 0 '
             '--plans %s %s' % (t, t, P % (t, 'plan_b1_ptfrozen_ew1_t0.01_c3.pt'),
                                P % (t, 'plan_b10_ptfrozen_ew1_t0.01_c3.pt')))
for s in seeds:  # gradient-free, light and heavy
    t = T % s
    L.append('job %s attack_ptfrozen_t0.01_greedy_b10.json log_attack_t0.01_greedy_b10.txt Euler/rona_attack_greedy.py '
             '--tag %s --plugin_trust frozen --tau0 0.01 --budgets 10 --cpu 0 --suffix _b10' % (t, t))
    L.append('job %s replaygft0.01_plan_b10_ptfrozen_t0.01_greedy.npz log_replaygft0.01.txt Euler/rona_replay.py '
             '--tag %s --plugin_trust frozen --tau0 0.01 --cap 3 --prefix replaygft0.01 --cpu 0 --plans %s'
             % (t, t, P % (t, 'plan_b10_ptfrozen_t0.01_greedy.pt')))
    L.append('job %s attack_ptfrozen_ew1_t0.01_greedy_b10.json log_attack_ew1_t0.01_greedy_b10.txt '
             'Euler/rona_attack_greedy.py --tag %s --plugin_trust frozen --inject_ew 1 --tau0 0.01 --budgets 10 '
             '--cpu 0 --suffix _b10' % (t, t))
    L.append('job %s replaygfew1t0.01_plan_b10_ptfrozen_ew1_t0.01_greedy.npz log_replaygfew1t0.01.txt '
             'Euler/rona_replay.py --tag %s --plugin_trust frozen --tau0 0.01 --cap 3 --inject_ew 1 '
             '--prefix replaygfew1t0.01 --cpu 0 --plans %s' % (t, t, P % (t, 'plan_b10_ptfrozen_ew1_t0.01_greedy.pt')))
with open('Exps/queue_low_floor.txt', 'w', newline='\n') as f:
    f.write('\n'.join(L) + '\n')
print(len(L) - 1, 'jobs')
