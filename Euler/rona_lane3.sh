#!/bin/bash
# Review round 3, lane 3 (replaces the rest of lane 2; ONE training at a time):
#  AT lambda selection on seed 0 by validation AP, AT and GAT seeds, cross-silo seeds 3-4, attacks.
source "$(dirname "$0")"/rona_fed_common.sh
run() {
  local T=$1 J=$2 S=$3; shift 3
  [ -f $R/$T/$J ] && { echo "skip $T $J"; return; }
  for try in 1 2; do
    echo "== $T -> $J (try $try) $(date +%H:%M)"
    python -u -W ignore Euler/$S --tag $T "$@" > $R/$T/log_${J%.json}.txt 2>&1
    [ -f $R/$T/$J ] && break
  done
  summ $R/$T/log_${J%.json}.txt
}
train() {
  local T=$1 S=$2; shift 2
  done_train $T && { echo "skip train $T"; return; }
  for try in 1 2; do
    rm -rf $R/$T; mkdir -p $R/$T
    echo "== train $T (try $try) $(date +%H:%M)"
    python -u -W ignore Euler/$S --tag $T "$@" > $R/$T/log.txt 2>&1
    done_train $T && break
  done
  grep RESULT $R/$T/log.txt | cut -c1-200
}
bestval() { grep "Validation" $R/$1/log.txt | sed 's/.*AP: \([0-9.]*\).*/\1/' | sort -g | tail -1; }
# AT: lambda in {0.1, 0.3} on seed 0 (lambda=1 is F_entente_gcnat_s0)
train F_entente_gcnatl01_s0 rona_run_at.py --fed Momentum --agg gcn --fedT 30 --seed 0 --at_lam 0.1
train F_entente_gcnatl03_s0 rona_run_at.py --fed Momentum --agg gcn --fedT 30 --seed 0 --at_lam 0.3
best=F_entente_gcnat; bv=$(bestval F_entente_gcnat_s0); lam=1
for c in "gcnatl01 0.1" "gcnatl03 0.3"; do set -- $c; v=$(bestval F_entente_$1_s0)
  if python -c "import sys;sys.exit(0 if float('$v')>float('$bv') else 1)"; then best=F_entente_$1; bv=$v; lam=$2; fi; done
echo "AT lambda chosen by best validation AP: $lam ($best, val AP $bv)" | tee $R/at_lambda_choice.txt
for s in 1 2; do train ${best}_s$s rona_run_at.py --fed Momentum --agg gcn --fedT 30 --seed $s --at_lam $lam; done
for s in 1 2; do train F_entente_gatn_s$s rona_run_b.py --fed Momentum --agg gatn --fedT 30 --seed $s; done
train F_entente_gat_s0 rona_run_b.py --fed Momentum --agg gat --fedT 30 --seed 0
# cross-silo seeds 3-4 (trainings that failed with OOM)
for T in F_sub_gmedn_s3 F_sub_gcn_s4 F_sub_gmedn_s4; do
  agg=${T#F_sub_}; agg=${agg%_s*}; s=${T##*_s}
  for f in $R/$T/attack*.json $R/$T/replay_c* $R/$T/fed_or.json; do rm -f $f; done
  train $T rona_run.py --fed Momentum --agg $agg --K 4 --cluster_fname optc_subnet.json --fedT 30 --seed $s
done
# attacks
for t in gcnat gcnatl01 gcnatl03; do run F_entente_${t}_s0 attack.json rona_attack.py --budgets 1 10; done
for s in 1 2; do run ${best}_s$s attack.json rona_attack.py --budgets 1 10; done
for s in 0 1 2; do
  run F_entente_gatn_s$s attack.json rona_attack_b.py --budgets 1 10
  run F_entente_gatn_s$s attack_ptfrozen.json rona_attack_b.py --plugin_trust frozen --budgets 1 10
done
run F_entente_gat_s0 attack.json rona_attack_b.py --budgets 1 10
bash Euler/rona_fed_seq34.sh
echo "LANE3 DONE $(date +%H:%M)"
