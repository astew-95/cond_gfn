#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

configs=(configs/cluster/*.yaml)
if ((${#configs[@]} == 0)); then
    echo "No cluster configs found."
    exit 1
fi

mkdir -p logs/preflight

for config in "${configs[@]}"; do
    name="$(basename "$config" .yaml)"
    echo "Checking $name"

    if python -u scripts/train.py --config "$config" --steps 2 --output "runs/preflight/$name" > "logs/preflight/$name.log" 2>&1; then
        echo "PASSED: $name"
    else
        echo "FAILED: $name"
        tail -n 60 "logs/preflight/$name.log"
        exit 1
    fi
done

echo "All training preflights passed."