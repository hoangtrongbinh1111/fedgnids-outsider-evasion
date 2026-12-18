#!/bin/bash
# Like rona_wait.sh, but requires two consecutive empty checks (60 s apart), which covers
# the gap between two queues chained in one shell.
n=0
while [ $n -lt 2 ]; do
  c=$(powershell -NoProfile -Command "@(Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -match '$1' -and \$_.CommandLine -notmatch 'rona_wait' -and \$_.Name -ne 'powershell.exe' }).Count")
  if [ "$c" = "0" ]; then n=$((n+1)); else n=0; fi
  sleep 60
done
