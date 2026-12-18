#!/bin/bash
# Dynamic job queue (review round 5). Re-reads the queue file before every job, so jobs can be
# appended or reordered while the lane runs.
#   bash Euler/rona_qrun.sh Exps/queue_A.txt A        [PY=/path/to/python]
# Line formats (blank lines and lines starting with # are ignored; "END" stops the lane once
# nothing runnable is left):
#   train <TAG> <python args...>                 done = ckpt.pt + RESULT in log.txt
#   job   <TAG> <OUTFILE> <LOG> <python args...> done = Exps/rona/<TAG>/<OUTFILE> exists;
#                                                runs only after <TAG> finished training
# A job that fails twice is recorded in Exps/qfail_<lane>.txt and skipped.
source "$(dirname "$0")"/rona_fed_common.sh
PY=${PY:-python}
Q=$1; L=$2; FAIL=Exps/qfail_$L.txt; touch $FAIL
nfail() { grep -cxF "$1" $FAIL; }
# wait until NEED_GB of commit memory is free (Windows commits ~10 GB per CUDA process)
NEED_GB=${NEED_GB:-0}
wait_mem() {
  [ "$NEED_GB" = "0" ] && return
  while true; do
    free=$(powershell -NoProfile -c "\$o=Get-CimInstance Win32_OperatingSystem; [int](\$o.FreeVirtualMemory/1MB)")
    [ "${free//[^0-9]/}" -ge "$NEED_GB" ] 2>/dev/null && return
    sleep 60
  done
}
while true; do
  ran=0; pending=0
  while read -r kind T rest; do
    rest=${rest%$''}
    [ -z "$kind" ] && continue
    case $kind in \#*) continue;; esac
    if [ "$kind" = "END" ]; then continue; fi
    key="$kind $T $rest"
    [ "$(nfail "$key")" -ge 2 ] && continue
    if [ "$kind" = "train" ]; then
      done_train $T && continue
      ran=1; wait_mem
      rm -rf $R/$T; mkdir -p $R/$T
      echo "== [$L] train $T $(date '+%m-%d %H:%M')"
      $PY -u -W ignore $rest --tag $T < /dev/null > $R/$T/log.txt 2>&1
      if done_train $T; then grep RESULT $R/$T/log.txt | cut -c1-160; else echo "   FAILED"; tail -3 $R/$T/log.txt; echo "$key" >> $FAIL; fi
      break
    elif [ "$kind" = "job" ]; then
      set -- $rest; OUT=$1; LOG=$2; shift 2
      [ -f $R/$T/$OUT ] && continue
      if ! done_train $T; then pending=1; continue; fi
      ran=1; wait_mem
      echo "== [$L] $T -> $OUT $(date '+%m-%d %H:%M')"
      $PY -u -W ignore "$@" < /dev/null > $R/$T/$LOG 2>&1
      if [ -f $R/$T/$OUT ]; then summ $R/$T/$LOG; grep -h "^RESULT\|^SUMMARY" $R/$T/$LOG | cut -c1-200; else echo "   FAILED"; tail -3 $R/$T/$LOG; echo "$key" >> $FAIL; fi
      break
    fi
  done < $Q
  if [ $ran -eq 0 ]; then
    if grep -qx "END" $Q && [ $pending -eq 0 ]; then echo "== [$L] queue empty $(date '+%m-%d %H:%M')"; exit 0; fi
    sleep 120
  fi
done
