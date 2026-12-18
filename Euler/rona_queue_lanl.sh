#!/bin/bash
# Run a job list with bounded parallelism (Windows commit limit: ~2 CUDA processes).
# Each line of the job file: <mode> <tag> [args...]   (mode = run | attack)
# usage: bash Euler/rona_queue.sh jobs.txt [parallel]
cd "$(dirname "$0")/.."
P=${2:-2}
grep -v -E '^\s*(#|$)' "$1" | xargs -P "$P" -I{} env ENV=${ENV:-entente2} bash -c 'ENV=${ENV:-entente2} bash Euler/rona_launch_lanl.sh {} | sed "s/^/[{}] /" | cut -c1-400'
