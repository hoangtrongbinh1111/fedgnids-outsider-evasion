#!/bin/bash
# Block while any process whose command line matches $1 is alive (Git Bash ps cannot see
# processes started by other shells, so ask Windows).
while [ "$(powershell -NoProfile -Command "@(Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -match '$1' -and \$_.CommandLine -notmatch 'rona_wait' -and \$_.Name -ne 'powershell.exe' }).Count")" != "0" ]; do sleep 60; done
