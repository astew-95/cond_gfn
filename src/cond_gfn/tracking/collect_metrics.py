"""Collect run summaries into a single CSV without loading checkpoints."""
import csv
import json
from pathlib import Path


def collect_metrics(runs_directory, output_path):
    rows = []
    for path in sorted(Path(runs_directory).glob("*/summary.json")):
        summary = json.loads(path.read_text())
        rows.append({"run_id": path.parent.name, **summary})
    columns = sorted({key for row in rows for key in row})
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return rows
