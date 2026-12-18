#!/bin/bash
# GPU training lane (one training at a time): subnet-partition models, then Soft Median T=0.01 seeds 1-4
source "$(dirname "$0")"/rona_fed_common.sh
wait_train F_sub_gcn_s0
for T in $SUB_TAGS; do
  done_train $T && continue
  agg=${T#F_sub_}; agg=${agg%_s*}; s=${T##*_s}
  mkdir -p $R/$T; echo "== train $T $(date +%H:%M)"
  python -u -W ignore Euler/rona_run.py --tag $T --fed Momentum --agg $agg --K 4 --cluster_fname optc_subnet.json --fedT 30 --seed $s > $R/$T/log.txt 2>&1
  grep RESULT $R/$T/log.txt | cut -c1-200
done
for s in 1 2 3 4; do
  T=F_entente_softmedT001_s$s; done_train $T && continue
  mkdir -p $R/$T; echo "== train $T $(date +%H:%M)"
  python -u -W ignore Euler/rona_run_b.py --tag $T --fed Momentum --agg softmed --softmed_T 0.01 --fedT 30 --seed $s > $R/$T/log.txt 2>&1
  grep RESULT $R/$T/log.txt | cut -c1-200
done
echo "LANE T DONE $(date +%H:%M)"
