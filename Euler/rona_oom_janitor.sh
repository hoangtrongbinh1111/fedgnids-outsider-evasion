#!/bin/bash
# Every 2 min: drop qfail_<lane> entries whose job died of "not enough memory", so OOM kills
# (e.g. WSL or another workload taking memory) do not use up the job's two attempts.
cd "$(dirname "$0")/.."/Exps
while true; do
  for f in qfail_*.txt; do
    [ -s "$f" ] || continue
    : > "$f.new"
    while IFS= read -r line; do
      set -- $line; T=$2; LOG=$4
      [ "$1" = "train" ] && LOG=log.txt
      if grep -qE "not enough memory|CUDA out of memory|bad allocation|MemoryError" "rona/$T/$LOG" 2>/dev/null; then
        echo "$(date '+%m-%d %H:%M') cleared OOM: $T $3" >> oom_janitor.log
      else
        echo "$line" >> "$f.new"
      fi
    done < "$f"
    mv "$f.new" "$f"
  done
  sleep 120
done
