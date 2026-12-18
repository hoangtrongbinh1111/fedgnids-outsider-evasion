#!/bin/bash
# CPU replay lane: replay every plan of a subnet model into each silo view, then OR-combine
source "$(dirname "$0")"/rona_fed_common.sh
for T in $SUB_TAGS; do
  sf=$(sf_of $T)
  until [ -f $R/$T/attack${sf}_c2.json ]; do sleep 120; done
  plans=""; for v in "" _c3 _c2; do for b in 1 10; do plans="$plans $R/$T/plan_b$b$sf$v.pt"; done; done
  for k in 0 1 2 3; do
    echo "== replay $T silo $k $(date +%H:%M)"
    python -u -W ignore Euler/rona_replay.py --tag $T $(pt_of $T) --client $k --prefix replay_c$k --threads 8 --plans clean $plans > $R/$T/replay_c$k.log 2>&1
    grep REPLAY $R/$T/replay_c$k.log | sed 's/.*npz //' | cut -c1-160
  done
  names="clean"; for v in "" _c3 _c2; do for b in 1 10; do names="$names plan_b$b$sf$v"; done; done
  python Euler/rona_fed_or.py --tag $T --plans $names --out fed_or.json | cut -c1-400
done
echo "LANE R DONE $(date +%H:%M)"
