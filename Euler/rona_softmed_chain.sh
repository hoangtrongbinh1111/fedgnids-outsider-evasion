#!/bin/bash
# Soft Median (T=0.01) seeds 1-2: training on CPU (GPU training fails: Windows commit limit with
# Docker resident), attack with plug-in trust on GPU. Seed 1 training is started separately.
cd "$(dirname "$0")/.."
source /c/Users/Admin/anaconda3/etc/profile.d/conda.sh
R=Exps/rona
done_train() { [ -f $R/$1/ckpt.pt ] && grep -q RESULT $R/$1/log.txt 2>/dev/null; }
for s in 1 2; do
  T=F_entente_softmedT001_s$s
  if [ $s = 1 ]; then
    until done_train $T || grep -q "Error" $R/$T/log.txt; do sleep 120; done
  elif ! done_train $T; then
    conda activate entente_cpu
    echo "== train $T (CPU) $(date +%H:%M)"
    python -u -W ignore Euler/rona_run_b.py --tag $T --fed Momentum --agg softmed --softmed_T 0.01 --fedT 30 --seed $s --cpu 1 --threads 8 > $R/$T/log.txt 2>&1
  fi
  grep RESULT $R/$T/log.txt | cut -c1-200
  done_train $T || { echo "train $T failed"; continue; }
  conda activate entente2
  export CUDA_MODULE_LOADING=LAZY PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
  echo "== attack $T + plug-in trust (GPU) $(date +%H:%M)"
  python -u -W ignore Euler/rona_attack_b.py --tag $T --plugin_trust frozen > $R/$T/attack_log_ptfrozen.txt 2>&1
  grep -E "CLEAN|ATTACK" $R/$T/attack_log_ptfrozen.txt | cut -c1-220
done
echo "CHAIN DONE $(date +%H:%M)"
