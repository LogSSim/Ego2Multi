#!/usr/bin/env bash
set -euo pipefail

run=$1
bank=$2
paired_code=$3
shards=$4
mkdir -p "$run/logs/physics"
cd "$run"
pids=()
for ((i=0; i<shards; i++)); do
    python3 "$paired_code/env_run.py" lemon 0 "$run/lemon_setting1_smooth_bank.py" \
        prepare --bank "$bank" --shard "$i" --shards "$shards" \
        > "$run/logs/physics/shard_${i}.log" 2>&1 &
    pids+=("$!")
done
failures=0
for pid in "${pids[@]}"; do
    wait "$pid" || ((failures += 1))
done
if ((failures)); then
    printf '%s physics workers reported failure\n' "$failures" >&2
fi
exec python3 "$paired_code/env_run.py" lemon 0 "$run/lemon_setting1_smooth_bank.py" finish --bank "$bank"
