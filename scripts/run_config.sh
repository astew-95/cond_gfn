#!/usr/bin/env bash
set -euo pipefail

python scripts/train.py --config "configs/$1.yaml"
python scripts/collect_results.py --config configs/$1.yaml --output runs/$1/summary.csv
python scripts/plot_results.py --runs-dir "runs/$1" --open