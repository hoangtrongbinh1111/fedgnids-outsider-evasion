#!/bin/bash
# Review round 3, second GPU lane (parallel to rona_rev3_queue.sh; Docker stopped so RAM allows):
#  M3 semi-synthetic OpTC campaigns (attacks + per-edge replays), then AT and GAT trainings
#  (each waits for >= 16 GB free virtual memory and is retried once on failure), then their attacks.
source "$(dirname "$0")"/rona_fed_common.sh
freevirt() { powershell -c "[math]::Floor((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1MB)" | tr -d '\r'; }
waitmem() { until [ "$(freevirt)" -ge ${1:-16} ]; do sleep 60; done; }
run() {  # run <tag> <outjson> <script> <args...>
  local T=$1 J=$2 S=$3; shift 3
  [ -f $R/$T/$J ] && { echo "skip $T $J"; return; }
  for try in 1 2; do
    waitmem 7
    echo "== $T -> $J (try $try) $(date +%H:%M)"
    python -u -W ignore Euler/$S --tag $T "$@" > $R/$T/log_${J%.json}.txt 2>&1
    [ -f $R/$T/$J ] && break
  done
  summ $R/$T/log_${J%.json}.txt
}
train() {  # train <tag> <script> <args...>
  local T=$1 S=$2; shift 2
  done_train $T && { echo "skip train $T"; return; }
  mkdir -p $R/$T
  for try in 1 2; do
    waitmem 16
    echo "== train $T (try $try) $(date +%H:%M)"
    python -u -W ignore Euler/$S --tag $T "$@" > $R/$T/log.txt 2>&1
    done_train $T && break
  done
  grep RESULT $R/$T/log.txt | cut -c1-200
}
# M3: semi-synthetic campaigns, GCN and GMed-T, seeds 0-2
for k in 0 1 2; do
  P=Exps/plans/optc_synth_c$k.pt
  for s in 0 1 2; do
    run F_entente_gcn_s$s attack_synthoptc_synth_c$k.json rona_attack.py --synth $P --budgets 1 10
    run F_entente_gmedn_s$s attack_ptfrozen_synthoptc_synth_c$k.json rona_attack.py --plugin_trust frozen --synth $P --budgets 1 10
  done
done
# adversarial training (GCN) and GAT encoders, seeds 0-2
for s in 0 1 2; do
  train F_entente_gcnat_s$s rona_run_at.py --fed Momentum --agg gcn --fedT 30 --seed $s
  train F_entente_gatn_s$s rona_run_b.py --fed Momentum --agg gatn --fedT 30 --seed $s
done
train F_entente_gat_s0 rona_run_b.py --fed Momentum --agg gat --fedT 30 --seed 0
for s in 0 1 2; do
  run F_entente_gcnat_s$s attack.json rona_attack.py --budgets 1 10
  run F_entente_gatn_s$s attack.json rona_attack_b.py --budgets 1 10
  run F_entente_gatn_s$s attack_ptfrozen.json rona_attack_b.py --plugin_trust frozen --budgets 1 10
done
run F_entente_gat_s0 attack.json rona_attack_b.py --budgets 1 10
echo "LANE2 DONE $(date +%H:%M)"
