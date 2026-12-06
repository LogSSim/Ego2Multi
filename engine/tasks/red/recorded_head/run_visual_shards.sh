#!/usr/bin/env bash
set -euo pipefail
launcher="$1"; visual_python="$2"; script="$3"; taskout="$4"; source_data="$5"; previous="$6"; cache="$7"
ulimit -c 0
for shard in $(seq 0 5); do
    nohup setsid --fork bash "$launcher" "$visual_python" "$script" "$taskout" --data "$source_data" \
        --previous "$previous" --cache "$cache" --preview --lama-cpu --shard "$shard" --shards 6 \
        >> "$taskout/logs/clean_observations_$shard.log" 2>&1 < /dev/null
    sleep 1
done
