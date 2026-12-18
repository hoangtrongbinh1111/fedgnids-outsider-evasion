#!/bin/bash
# Per-edge replays for the review analyses (CPU env). One python process per call
# (model loaded once, several plans).  usage: bash Euler/rona_replay_all.sh <seed>
cd "$(dirname "$0")/.."
source /c/Users/Admin/anaconda3/etc/profile.d/conda.sh
conda activate entente_cpu
s=$1
D=Exps/rona
P="python -u -W ignore Euler/rona_replay.py --threads 4"
G=F_entente_gcn_s$s; M=F_entente_gmedn_s$s
# undefended GCN: clean + its own adaptive plans
$P --tag $G --plans clean $D/$G/plan_b{1,2,5,10}.pt 2>&1 | grep REPLAY
# GMed-T (plug-in frozen trust): clean, own adaptive plans, stealthy plans, and transfer plans
# crafted against GCN and against gmedn without trust (same seed)
TR=""; for b in 1 2 5 10; do TR="$TR $D/$G/plan_b$b.pt"; [ -f $D/$M/plan_b$b.pt ] && TR="$TR $D/$M/plan_b$b.pt"; done
$P --tag $M --plugin_trust frozen --plans clean $D/$M/plan_b{1,2,5,10}_ptfrozen.pt \
   $D/$M/plan_b{1,2,5,10}_ptfrozen_s0.1_m0.pt $TR 2>&1 | grep REPLAY
# idealized familiar-path attacker: malicious pairs count as familiar (non-adaptive plans)
$P --tag $M --plugin_trust frozen --familiar 1 --prefix replayfam --plans clean $D/$M/plan_b{1,2,5,10}_ptfrozen.pt 2>&1 | grep REPLAY
# trust sensitivity (clean): tau0 sweep at cap 3, cap sweep at tau0 0.1
for t0 in 0 0.05 0.3 0.5 1; do
  $P --tag $M --plugin_trust frozen --tau0 $t0 --cap 3 --prefix sweep_t${t0}_c3 --plans clean 2>&1 | grep REPLAY
done
for cp in 1 10 30; do
  $P --tag $M --plugin_trust frozen --tau0 0.1 --cap $cp --prefix sweep_t0.1_c${cp} --plans clean 2>&1 | grep REPLAY
done
echo DONE $s
