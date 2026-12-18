#!/bin/bash
# Soft Median (T=0.01) seeds 1-4 on GPU (Docker stopped, enough commit memory): train, then
# attack with plug-in frozen trust, one job at a time.
source "$(dirname "$0")"/rona_fed_common.sh
for s in 2 3 4; do
  T=F_entente_softmedT001_s$s; mkdir -p $R/$T
  if ! done_train $T; then
    echo "== train $T $(date +%H:%M)"
    python -u -W ignore Euler/rona_run_b.py --tag $T --fed Momentum --agg softmed --softmed_T 0.01 --fedT 30 --seed $s > $R/$T/log.txt 2>&1
    grep RESULT $R/$T/log.txt | cut -c1-200
    done_train $T || { echo "train $T FAILED"; grep -m2 -i "error" $R/$T/log.txt | cut -c1-200; continue; }
  fi
  [ -f $R/$T/attack_ptfrozen.json ] && continue
  echo "== attack $T + plug-in trust $(date +%H:%M)"
  python -u -W ignore Euler/rona_attack_b.py --tag $T --plugin_trust frozen --budgets 1 10 > $R/$T/attack_log_ptfrozen.txt 2>&1
  summ $R/$T/attack_log_ptfrozen.txt
done
echo "SOFTMED234 DONE $(date +%H:%M)"
