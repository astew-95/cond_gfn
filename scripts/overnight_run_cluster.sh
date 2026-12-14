#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

config_dir="${1:-configs/cluster}"
configs=("$config_dir"/*.yaml)

if ((${#configs[@]} == 0)); then
    echo "No YAML configs found in $config_dir"
    exit 1
fi

log_dir="logs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$log_dir"
failed=0

for config in "${configs[@]}"; do
    name="$(basename "$config" .yaml)"
    echo "Starting $name"

    if "${PYTHON:-python}" -u scripts/train.py --config "$config" > "$log_dir/$name.log" 2>&1; then
        echo "Completed $name"
    else
        echo "FAILED $name — see $log_dir/$name.log"
        failed=1
    fi
done

exit "$failed"