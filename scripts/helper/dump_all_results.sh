#!/usr/bin/env bash
set -euo pipefail

output="${1:-analysis-dump.json}"

# Default: skip potentially large loss histories.
# Enable with: INCLUDE_LOSS=1 bash dump_all_files.sh
export INCLUDE_LOSS="${INCLUDE_LOSS:-0}"

python - "$output" <<'PY'
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

root = Path(".")
output = Path(sys.argv[1]).resolve()
include_loss = os.environ.get("INCLUDE_LOSS") == "1"

skip = {
    "configs", "src", ".git", ".venv", "venv", "__pycache__",
    "checkpoints", "samples", "mcmc_references",
}
markers = {
    "config.yaml", "metadata.json", "comparison.json", "summary.json",
}

def read_json(path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        return {"read_error": str(exc)}

# Search once and avoid descending into large artifact folders.
run_dirs = set()

def walk_error(exc):
    print(f"Warning: {exc}", file=sys.stderr, flush=True)

print("Searching for run folders...", flush=True)
for current, dirs, files in os.walk(root, onerror=walk_error):
    dirs[:] = [name for name in dirs if name not in skip]
    if markers.intersection(files):
        run_dirs.add(Path(current))

print(f"Found {len(run_dirs)} candidate run folders", flush=True)
print(f"Include loss histories: {include_loss}", flush=True)

runs = []
for directory in sorted(run_dirs):
    print(f"Processing {directory}", flush=True)
    summary = read_json(directory / "summary.json")

    # Skip redundant folder-level aggregate summaries.
    aggregate = (
        isinstance(summary, dict)
        and any(
            isinstance(value, dict) and "std_across_seeds" in value
            for value in summary.values()
        )
    )
    if aggregate and not any(
        (directory / name).exists()
        for name in ("config.yaml", "metadata.json", "comparison.json")
    ):
        continue

    record = {"run": directory.as_posix()}

    config = directory / "config.yaml"
    if config.exists():
        try:
            record["config_yaml"] = config.read_text()
        except Exception as exc:
            record["config_read_error"] = str(exc)

    for name in ("metadata", "summary", "contexts"):
        value = read_json(directory / f"{name}.json")
        if value is not None:
            record[name] = value

    comparison = read_json(directory / "comparison.json")
    if isinstance(comparison, dict):
        history = comparison.pop("history", {})
        if isinstance(history, dict):
            compact_history = {}
            for model, entries in history.items():
                stride = max(1, math.ceil(len(entries) / 40))
                indices = sorted(
                    set(range(0, len(entries), stride))
                    | ({len(entries) - 1} if entries else set())
                )
                compact_history[model] = [
                    {
                        key: value
                        for key, value in entries[index].items()
                        if key != "per_context"
                    }
                    for index in indices
                ]
            comparison["history_compact"] = compact_history

        # Preserve final/equal-step per-context results and benchmarks.
        record["comparison"] = comparison

    metrics_path = directory / "metrics.jsonl"
    if include_loss and metrics_path.exists():
        print("  Reading loss history...", flush=True)
        groups = defaultdict(list)
        errors = 0

        with metrics_path.open() as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                    if row.get("metric") == "loss":
                        groups[row["split"]].append(row)
                except Exception:
                    errors += 1

        record["loss_windows"] = {}
        for split, rows in groups.items():
            rows.sort(key=lambda row: row["step"])
            window = max(1, math.ceil(len(rows) / 40))
            windows = []

            for start in range(0, len(rows), window):
                batch = rows[start:start + window]
                windows.append({
                    "first_step": batch[0]["step"],
                    "last_step": batch[-1]["step"],
                    "count": len(batch),
                    "mean_loss": (
                        sum(row["value"] for row in batch) / len(batch)
                    ),
                    "elapsed_seconds": batch[-1].get("elapsed_seconds"),
                })

            record["loss_windows"][split] = windows

        if errors:
            record["unreadable_metric_lines"] = errors

    runs.append(record)

payload = {
    "run_count": len(runs),
    "loss_histories_included": include_loss,
    "runs": runs,
}

# Write to a temporary file, then replace the output after success.
temporary = output.with_name(output.name + ".tmp")
temporary.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
temporary.replace(output)

print(f"Wrote {len(runs)} run records to {output}", flush=True)
print(f"Size: {output.stat().st_size / 1024:.1f} KiB", flush=True)
PY