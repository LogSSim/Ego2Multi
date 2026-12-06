#!/usr/bin/env bash
set -euo pipefail
task_out="$1"; task_data="$2"; prep_python="$3"
shift 3
nohup setsid --fork bash -c '
    task_out="$1"; task_data="$2"; prep_python="$3"
    shift 3
    printf "%s\n" "$$" > "$task_out/pipeline.pid"
    exec "$prep_python" -u ./h20_pipeline.py --out "$task_out" --data "$task_data" --gpus "$@" --timeout 42000
' _ "$task_out" "$task_data" "$prep_python" "$@" >> "$task_out/logs/pipeline.log" 2>&1 < /dev/null
