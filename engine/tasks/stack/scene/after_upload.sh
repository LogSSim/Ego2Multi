#!/usr/bin/env bash
set -euo pipefail
data="$1"; out="$2"; fixture="$3"; action_py="$4"; sim_py="$5"
shift 5
for gpu in "$@"; do
    test "$gpu" -ge 0
done
umask 077
exec 9>"$out/replay_pipeline.lock"
flock -n 9
while [ ! -s "$out/upload_verified.json" ]; do
    sleep 15
done
"$action_py" -u prepare_stack.py --data "$data" --out "$out" --split-only
"$action_py" -u stack_geometry.py --data "$data" --out "$out" >> "$out/logs/geometry.log" 2>&1 &
geometry_pid=$!
"$action_py" -u prepare_stack.py --data "$data" --out "$out" --gpus "$@" >> "$out/logs/actions.log" 2>&1
wait "$geometry_pid"
"$sim_py" -u replay_stack.py --data "$data" --out "$out" --fixture "$fixture" >> "$out/logs/replay.log" 2>&1
