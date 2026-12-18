#!/bin/bash
# wait for F_entente_gatn_s0 to finish training in lane 2, then stop lane 2 and start lane 3
source "$(dirname "$0")"/rona_fed_common.sh
until done_train F_entente_gatn_s0; do sleep 30; done
powershell -c "Get-CimInstance Win32_Process | ? { \$_.CommandLine -match 'rona_lane2.sh|F_entente_gcnat_s1' } | % { Stop-Process -Id \$_.ProcessId -Force }"
sleep 5; rm -rf $R/F_entente_gcnat_s1
bash Euler/rona_lane3.sh > Exps/lane3.out 2>&1
