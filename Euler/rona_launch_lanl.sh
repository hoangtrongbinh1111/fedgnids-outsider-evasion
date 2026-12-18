#!/bin/bash
# Launch one RoNA job, logging to Exps/rona/<tag>/<log>.
# usage: ENV=entente_cpu bash Euler/rona_launch.sh run|attack <tag> [args...]
#   run    -> Euler/rona_run_lanl.py   (log.txt)
#   attack -> Euler/rona_attack_lanl.py (attack_log.txt)
cd "$(dirname "$0")/.."
source /c/Users/Admin/anaconda3/etc/profile.d/conda.sh
conda activate ${ENV:-entente2}
export CUDA_MODULE_LOADING=LAZY
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
mode=$1; tag=$2; shift 2
mkdir -p Exps/rona/$tag
if [ "$mode" = "run" ]; then
  python -u -W ignore Euler/rona_run_lanl.py --tag $tag "$@" > Exps/rona/$tag/log.txt 2>&1
  grep RESULT Exps/rona/$tag/log.txt || tail -5 Exps/rona/$tag/log.txt
else
  python -u -W ignore Euler/rona_attack_lanl.py --tag $tag "$@" > Exps/rona/$tag/attack_log${LOGSUF}.txt 2>&1
  grep -E "CLEAN|ATTACK" Exps/rona/$tag/attack_log${LOGSUF}.txt || tail -5 Exps/rona/$tag/attack_log${LOGSUF}.txt
fi
