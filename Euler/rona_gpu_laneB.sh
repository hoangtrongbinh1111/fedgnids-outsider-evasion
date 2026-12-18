#!/bin/bash
# GPU lane B for the second review round (entente-63):
#  1) adaptive attack on the strongest clean checkpoint we have (released-code FedAvg, AP 0.832)
#  2) Soft Median (T=0.01) seeds 1-4, trained and attacked with plug-in trust (5-seed comparison)
cd "$(dirname "$0")/.."
source /c/Users/Admin/anaconda3/etc/profile.d/conda.sh
conda activate entente2
export CUDA_MODULE_LOADING=LAZY
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
R=Exps/rona
summ() { grep -E "CLEAN|ATTACK" $1 | python -c "import sys,json;[print('  ',l.split()[0], {k:round(v,4) for k,v in json.loads(l.split(' ',1)[1]).items() if k in ('budget','SR','SR_stealthy','inj_flag_rate','FPR','AP')}) for l in sys.stdin]"; }

echo "== E0_fedavg_gcn_s0 (released code, AP 0.832) $(date +%H:%M)"
python -u -W ignore Euler/rona_attack.py --tag E0_fedavg_gcn_s0 --budgets 1 10 > $R/E0_fedavg_gcn_s0/attack_log.txt 2>&1
summ $R/E0_fedavg_gcn_s0/attack_log.txt

for s in 1 2 3 4; do
  T=F_entente_softmedT001_s$s; mkdir -p $R/$T
  echo "== $T train $(date +%H:%M)"
  python -u -W ignore Euler/rona_run_b.py --tag $T --fed Momentum --agg softmed --softmed_T 0.01 --fedT 30 --seed $s > $R/$T/log.txt 2>&1
  grep RESULT $R/$T/log.txt | cut -c1-160
  python -u -W ignore Euler/rona_attack_b.py --tag $T --plugin_trust frozen > $R/$T/attack_log_ptfrozen.txt 2>&1
  echo "== $T + plug-in trust"; summ $R/$T/attack_log_ptfrozen.txt
done
echo "DONE $(date +%H:%M)"
