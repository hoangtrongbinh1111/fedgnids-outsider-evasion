#!/bin/bash
# GPU queue for the review experiments (entente-63). Waits until the baseline attacks of the
# other session (median, trmean) have written attack.json, then runs sequentially on the GPU.
cd "$(dirname "$0")/.."
source /c/Users/Admin/anaconda3/etc/profile.d/conda.sh
conda activate entente2
export CUDA_MODULE_LOADING=LAZY
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
R=Exps/rona
for t in median trmean; do
  until [ -f $R/F_entente_${t}_s0/attack.json ]; do sleep 120; done
done
echo "GPU free $(date +%H:%M)"
summ() { grep -E "CLEAN|ATTACK" $1 | python -c "import sys,json;[print('  ',l.split()[0], {k:round(v,4) for k,v in json.loads(l.split(' ',1)[1]).items() if k in ('budget','SR','SR_stealthy','inj_flag_rate','FPR','AP','AUC')}) for l in sys.stdin]"; }

# 1) RUNG with the MCP threshold set to the measured distance scale (gamma=0.3)
T=F_entente_runggam03_s0; mkdir -p $R/$T
python -u -W ignore Euler/rona_run_b.py --tag $T --fed Momentum --agg rung --rung_gamma 0.3 --fedT 30 --seed 0 > $R/$T/log.txt 2>&1
grep RESULT $R/$T/log.txt | cut -c1-200
python -u -W ignore Euler/rona_attack_b.py --tag $T > $R/$T/attack_log.txt 2>&1; echo "== $T"; summ $R/$T/attack_log.txt
python -u -W ignore Euler/rona_attack_b.py --tag $T --plugin_trust frozen > $R/$T/attack_log_ptfrozen.txt 2>&1; echo "== $T + trust"; summ $R/$T/attack_log_ptfrozen.txt

# 2) LANL semi-synthetic lateral movement (real red-team edges removed), low- and high-degree targets
for reg in low high; do
  P=Exps/plans/lanl_synth_$reg.pt
  python -u -W ignore Euler/rona_attack_lanl.py --tag L_entente_gcn_s0 --synth $P --budgets 1 5 > $R/L_entente_gcn_s0/attack_log_synth$reg.txt 2>&1
  echo "== LANL $reg GCN"; summ $R/L_entente_gcn_s0/attack_log_synth$reg.txt
  python -u -W ignore Euler/rona_attack_lanl.py --tag L_entente_gmedn_s0 --plugin_trust causal --synth $P --budgets 1 5 > $R/L_entente_gmedn_s0/attack_log_ptcausal_synth$reg.txt 2>&1
  echo "== LANL $reg GMed-T (causal)"; summ $R/L_entente_gmedn_s0/attack_log_ptcausal_synth$reg.txt
done
echo "DONE $(date +%H:%M)"
