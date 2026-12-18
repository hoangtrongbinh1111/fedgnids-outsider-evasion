#!/bin/bash
# usage: rona_farm_grid.sh "<seeds>"   ; runs the defense grid and the quiet-farming attack per seed
cd "$(dirname "$0")/.."
PY=/c/Users/Admin/anaconda3/envs/entente_cpu/python.exe
for s in $1; do
  T=F_entente_gmedn_s$s
  D=Exps/rona/$T
  # defense grid: online history worth less than validated history (increment w, cap on online counts)
  for cfg in "1 1" "0.34 1e9" "0.34 1"; do
    set -- $cfg
    out=grid_w$1_c$2
    [ -f $D/$out.json ] || $PY -u -W ignore Euler/rona_farm.py --tag $T --F 0 194 --modes gated causal --w $1 --ocap $2 --threads 4 --out $out > $D/$out.log 2>&1
  done
  # quiet farming (3 pairs per window) against frozen / causal / gated at full weight
  [ -f $D/quiet3.json ] || $PY -u -W ignore Euler/rona_farm.py --tag $T --F 194 --modes frozen causal gated --rate 3 --threads 4 --out quiet3 > $D/quiet3.log 2>&1
done
