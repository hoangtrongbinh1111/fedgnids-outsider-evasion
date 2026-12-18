#!/bin/bash
# seeds given as arguments; one process at a time per lane
cd "$(dirname "$0")/.."
for s in "$@"; do
  T=F_entente_gmedn_s$s
  [ -f Exps/rona/$T/farm.json ] && continue
  /c/Users/Admin/anaconda3/envs/entente_cpu/python.exe -u -W ignore Euler/rona_farm.py --tag $T --F 0 3 30 194 --threads 4 --out farm > Exps/rona/$T/farm.log 2>&1
done
