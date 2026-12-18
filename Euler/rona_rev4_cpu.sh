#!/bin/bash
# CPU replays for matched-FPR comparison of AT and GAT encoders
cd "$(dirname "$0")/.."
for s in 0 1 2; do
  t=F_entente_gcnatl01_s$s
  /c/Users/Admin/anaconda3/envs/entente2/python Euler/rona_replay.py --tag $t --plans clean Exps/rona/$t/plan_b1.pt Exps/rona/$t/plan_b10.pt --threads 8 && echo "DONE $t"
  t=F_entente_gatn_s$s
  /c/Users/Admin/anaconda3/envs/entente2/python Euler/rona_b_wrap.py Euler/rona_replay.py --tag $t --plans clean Exps/rona/$t/plan_b1.pt Exps/rona/$t/plan_b10.pt --threads 8 && echo "DONE $t"
  /c/Users/Admin/anaconda3/envs/entente2/python Euler/rona_b_wrap.py Euler/rona_replay.py --tag $t --plugin_trust frozen --prefix replaypt --plans clean Exps/rona/$t/plan_b1_ptfrozen.pt Exps/rona/$t/plan_b10_ptfrozen.pt --threads 8 && echo "DONE $t pt"
done
t=F_entente_gat_s0; /c/Users/Admin/anaconda3/envs/entente2/python Euler/rona_b_wrap.py Euler/rona_replay.py --tag $t --plans clean Exps/rona/$t/plan_b1.pt Exps/rona/$t/plan_b10.pt --threads 8 && echo "DONE $t"
echo REV4 CPU DONE
