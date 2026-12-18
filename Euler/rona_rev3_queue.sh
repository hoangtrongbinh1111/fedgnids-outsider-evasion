#!/bin/bash
# Review round 3 (GPU, one job at a time):
#  M5 familiar covering edges (GMed-T s0-4, hard filter s0), M4 ablation on 5 seeds,
#  M2 RUNG-l1/median/trmean + trust (s0), M6 cross-silo seeds 3-4.
source "$(dirname "$0")"/rona_fed_common.sh
run() {  # run <tag> <outjson> <script> <args...>
  local T=$1 J=$2 S=$3; shift 3
  [ -f $R/$T/$J ] && { echo "skip $T $J"; return; }
  echo "== $T -> $J $(date +%H:%M)"
  python -u -W ignore Euler/$S --tag $T "$@" > $R/$T/log_${J%.json}.txt 2>&1
  summ $R/$T/log_${J%.json}.txt
}
# M5
for s in 0 1 2 3 4; do run F_entente_gmedn_s$s attack_ptfrozen_famcov.json rona_attack.py --plugin_trust frozen --familiar_cover 1 --budgets 1 10; done
run F_entente_gmedn_s0 attack_ptfrozen_famcov_t0_c1.json rona_attack_b.py --plugin_trust frozen --tau0 0 --cap 1 --familiar_cover 1 --budgets 1 10
# M4
for s in 0 1 2 3 4; do run F_entente_gcn_s$s attack_ptfrozen.json rona_attack.py --plugin_trust frozen --budgets 1 10; done
for s in 1 2 3 4; do run F_entente_gmedn_s$s attack.json rona_attack.py --budgets 1 10; done
for s in 1 2 3 4; do run F_entente_gmedn_s$s attack_ptfrozen_t0_c1.json rona_attack_b.py --plugin_trust frozen --tau0 0 --cap 1 --budgets 1 10; done
# M2
for t in rungl1 median trmean; do run F_entente_${t}_s0 attack_ptfrozen.json rona_attack_b.py --plugin_trust frozen; done
echo "REV3 ATTACKS DONE $(date +%H:%M)"
