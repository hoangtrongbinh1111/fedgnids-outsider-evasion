#!/bin/bash
# Run the attack jobs of a job file one at a time, each as soon as its training
# checkpoint (Exps/rona/<tag>/clean.json) exists; gives up on a tag after 4 h.
# Logs go to attack_log<suf>.txt,
#   suf = [_pt<plugin trust mode>]_stealth[<lambda unless 1>][_m<margin unless 1>][_transfer][_t<tau0>_c<cap>].
# usage: bash Euler/rona_attack_lane_b.sh Exps/jobs_X.txt
cd "$(dirname "$0")/.."
grep -v -E '^\s*(#|$)' "$1" | while read -r mode tag rest; do
  for i in $(seq 1 240); do [ -f Exps/rona/$tag/clean.json ] && break; sleep 60; done
  if [ ! -f Exps/rona/$tag/clean.json ]; then echo "SKIP $tag (no checkpoint)"; continue; fi
  suf=""
  lam=$(echo "$rest" | sed -n 's/.*--stealth \([0-9.]*\).*/\1/p')
  [ -n "$lam" ] && suf="_stealth$( [ "$lam" = "1" ] || echo "$lam")"
  mg=$(echo "$rest" | sed -n 's/.*--margin \([0-9.]*\).*/\1/p')
  [ -n "$mg" ] && [ "$mg" != "1" ] && suf="${suf}_m$mg"
  pt=$(echo "$rest" | sed -n 's/.*--plugin_trust \([a-z]*\).*/\1/p')
  [ -n "$pt" ] && suf="_pt$pt$suf"
  t0=$(echo "$rest" | sed -n 's/.*--tau0 \([0-9.]*\).*/\1/p'); cp=$(echo "$rest" | sed -n 's/.*--cap \([0-9]*\).*/\1/p')
  [ -n "$t0$cp" ] && suf="${suf}_t${t0}_c${cp}"
  case "$rest" in *--transfer_from*) suf="${suf}_transfer";; esac
  echo "START $tag $suf $(date +%H:%M)"
  LOGSUF=$suf ENV=${ENV:-entente2} bash Euler/rona_launch_b.sh $mode $tag $rest < /dev/null | cut -c1-300
  echo "END $tag $(date +%H:%M)"
done
