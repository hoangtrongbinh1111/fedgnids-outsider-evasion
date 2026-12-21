#!/bin/bash
# usage: strong_job.sh SEED BUDGETS STEPS RESTARTS   -> strong PGD on gmedn seed
s=$1; b=$2; st=$3; r=$4
cd "$(dirname "$0")/.."
export CUDA_MODULE_LOADING=LAZY STRONG_RESTARTS=$r
tag=F_entente_gmedn_s$s; suf=_strong${st}r${r}
[ -f Exps/rona/$tag/attack_ptfrozen$suf.json ] && exit 0
python -u -W ignore Euler/rona_attack_strong.py --tag $tag --plugin_trust frozen --budgets $b --steps $st --suffix $suf > Exps/rona/$tag/attack_log_strong${st}r${r}.txt 2>&1
