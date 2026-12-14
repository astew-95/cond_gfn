#!/usr/bin/env bash
set -euo pipefail

# Bash wrapper that forwards the training arguments, collects and plots that experiment’s results, then opens the saved PNGs.

# Train, collect this experiment's results, save PNGs, and open them.
# Accepts the same arguments as scripts/train.py.

# Locate the project even when launched from another directory.
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$project_root"

python_command="${PYTHON:-python}"

# The pipeline performs training, collection, plotting, and opening.
python scripts/train.py "$@" # example run: 
python scripts/collect_results.py
python scripts/plot_results.py --open