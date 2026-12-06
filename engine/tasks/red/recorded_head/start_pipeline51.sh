#!/usr/bin/env bash
set -euo pipefail
task_out="$1"; task_data="$2"; prep_python="$3"; gpu="$4"
nohup setsid --fork bash -c '
    printf "%s\n" "$$" > "$1/pipeline.pid"
    exec "$3" -u ./h20_pipeline.py --out "$1" --data "$2" --gpus "$4" --timeout 42000
' _ "$task_out" "$task_data" "$prep_python" "$gpu" > "$task_out/logs/pipeline.log" 2>&1 < /dev/null
