#!/bin/bash
# Run the attack jobs of a job file one at a time, each as soon as its training
# checkpoint (Exps/rona/<tag>/clean.json) exists; gives up on a tag after 4 h.
# Logs go to attack_log<suf>.txt with suf = _stealth[<lambda unless 1>][_transfer].
# usage: bash Euler/rona_attack_lane.sh Exps/jobs_E1.txt
cd "$(dirname "$0")/.."
grep -v -E '^\s*(#|$)' "$1" | while read -r mode tag rest; do
  for i in $(seq 1 240); do [ -f Exps/rona/$tag/clean.json ] && break; sleep 60; done
  if [ ! -f Exps/rona/$tag/clean.json ]; then echo "SKIP $tag (no checkpoint)"; continue; fi
  suf=""
  lam=$(echo "$rest" | sed -n 's/.*--stealth \([0-9.]*\).*/\1/p')
  [ -n "$lam" ] && suf="_stealth$( [ "$lam" = "1" ] || echo "$lam")"
  case "$rest" in *--transfer_from*) suf="${suf}_transfer";; esac
  echo "START $tag $suf $(date +%H:%M)"
  LOGSUF=$suf ENV=${ENV:-entente2} bash Euler/rona_launch.sh $mode $tag $rest < /dev/null | cut -c1-300
  echo "END $tag $(date +%H:%M)"
done
