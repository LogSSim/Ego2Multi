#!/usr/bin/env bash
set -uo pipefail
visual_python="$1"
visual_source="$2"
taskout="$3"
shift 3
for attempt in $(seq 1 12); do
    "$visual_python" -u "$visual_source" --out "$taskout" "$@"
    visual_exit=$?
    if ((visual_exit==0)); then exit 0; fi
    if ((visual_exit!=134 && visual_exit!=135 && visual_exit!=137 && visual_exit!=139)); then exit "$visual_exit"; fi
    printf 'visual worker exited %s, recovering completed episodes (attempt %s)\n' "$visual_exit" "$attempt"
    sleep 12
done
exit 1
