#!/bin/bash
# usage: stealth_job.sh SEED LAMBDA MARGIN
s=$1; lam=$2; mg=$3
cd "$(dirname "$0")/.."
export CUDA_MODULE_LOADING=LAZY
tag=F_entente_gmedn_s$s; suf=_sw
f=Exps/rona/$tag/attack_ptfrozen_s${lam}_m${mg}${suf}.json
[ -f $f ] && exit 0
python -u -W ignore Euler/rona_attack.py --tag $tag --plugin_trust frozen --budgets 5 10 --stealth $lam --margin $mg --suffix $suf > Exps/rona/$tag/attack_log_stealth${lam}_m${mg}${suf}.txt 2>&1
