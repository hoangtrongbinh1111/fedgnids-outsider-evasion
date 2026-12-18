#!/bin/bash
# Single GPU queue (RAM does not allow two jobs at once): for each subnet-partition model
# train -> adaptive attacks in the global view and in the views of silos 3 and 2 -> replay every
# plan into each silo -> OR-combine; then Soft Median T=0.01 seeds 1-4 with plug-in trust.
source "$(dirname "$0")"/rona_fed_common.sh
for T in F_sub_gcn_s3 F_sub_gmedn_s3 F_sub_gcn_s4 F_sub_gmedn_s4; do
  agg=${T#F_sub_}; agg=${agg%_s*}; s=${T##*_s}; sf=$(sf_of $T); pt=$(pt_of $T)
  if ! done_train $T; then
    mkdir -p $R/$T; echo "== train $T $(date +%H:%M)"
    python -u -W ignore Euler/rona_run.py --tag $T --fed Momentum --agg $agg --K 4 --cluster_fname optc_subnet.json --fedT 30 --seed $s > $R/$T/log.txt 2>&1
    grep RESULT $R/$T/log.txt | cut -c1-200
  fi
  for v in All 3 2; do
    f=$sf; [ $v != All ] && f=${sf}_c$v
    [ -f $R/$T/attack$f.json ] && continue
    echo "== attack $T view $v $(date +%H:%M)"
    python -u -W ignore Euler/rona_attack.py --tag $T $pt --client $v --budgets 1 10 > $R/$T/attack_log$f.txt 2>&1
    summ $R/$T/attack_log$f.txt
  done
  plans=""; names="clean"
  for v in "" _c3 _c2; do for b in 1 10; do plans="$plans $R/$T/plan_b$b$sf$v.pt"; names="$names plan_b$b$sf$v"; done; done
  for k in 0 1 2 3; do
    [ -f $R/$T/replay_c${k}_plan_b10${sf}_c2.npz ] && continue
    echo "== replay $T silo $k $(date +%H:%M)"
    python -u -W ignore Euler/rona_replay.py --tag $T $pt --client $k --prefix replay_c$k --cpu 0 --plans clean $plans > $R/$T/replay_c$k.log 2>&1
    grep REPLAY $R/$T/replay_c$k.log | sed 's/.*npz //' | cut -c1-160
  done
  python Euler/rona_fed_or.py --tag $T --plans $names --out fed_or.json | cut -c1-300
done
for s in 1 2 3 4; do
  T=F_entente_softmedT001_s$s
  if ! done_train $T; then
    mkdir -p $R/$T; echo "== train $T $(date +%H:%M)"
    python -u -W ignore Euler/rona_run_b.py --tag $T --fed Momentum --agg softmed --softmed_T 0.01 --fedT 30 --seed $s > $R/$T/log.txt 2>&1
    grep RESULT $R/$T/log.txt | cut -c1-200
  fi
  [ -f $R/$T/attack_ptfrozen.json ] && continue
  echo "== attack $T + plug-in trust $(date +%H:%M)"
  python -u -W ignore Euler/rona_attack_b.py --tag $T --plugin_trust frozen > $R/$T/attack_log_ptfrozen.txt 2>&1
  summ $R/$T/attack_log_ptfrozen.txt
done
echo "SEQ DONE $(date +%H:%M)"
