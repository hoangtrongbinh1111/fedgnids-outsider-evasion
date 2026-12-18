#!/bin/bash
# GPU attack lane: per-view adaptive attacks on the subnet models, then Soft Median + plug-in trust
source "$(dirname "$0")"/rona_fed_common.sh
for T in $SUB_TAGS; do
  wait_train $T
  for v in All 3 2; do
    sf=$(sf_of $T); [ $v != All ] && sf=${sf}_c$v
    [ -f $R/$T/attack$sf.json ] && continue
    echo "== attack $T view $v $(date +%H:%M)"
    python -u -W ignore Euler/rona_attack.py --tag $T $(pt_of $T) --client $v --budgets 1 10 > $R/$T/attack_log$sf.txt 2>&1
    summ $R/$T/attack_log$sf.txt
  done
done
for s in 1 2 3 4; do
  T=F_entente_softmedT001_s$s; wait_train $T
  [ -f $R/$T/attack_ptfrozen.json ] && continue
  echo "== attack $T + plug-in trust $(date +%H:%M)"
  python -u -W ignore Euler/rona_attack_b.py --tag $T --plugin_trust frozen > $R/$T/attack_log_ptfrozen.txt 2>&1
  summ $R/$T/attack_log_ptfrozen.txt
done
echo "LANE A DONE $(date +%H:%M)"
