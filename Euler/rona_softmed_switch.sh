#!/bin/bash
# when seed 1's attack (all budgets) is done, stop the old queue and run seeds 2-4 with budgets 1 and 10
cd "$(dirname "$0")/.."
until [ -f Exps/rona/F_entente_softmedT001_s1/attack_ptfrozen.json ]; do sleep 30; done
powershell -c "Get-CimInstance Win32_Process | ? { \$_.CommandLine -match 'rona_softmed_gpu.sh|softmedT001_s2' } | % { Stop-Process -Id \$_.ProcessId -Force }"
sleep 5
rm -rf Exps/rona/F_entente_softmedT001_s2
bash Euler/rona_softmed_gpu234.sh > Exps/softmed_gpu234.out 2>&1
