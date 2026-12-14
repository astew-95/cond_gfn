#!/usr/bin/env bash
set -euo pipefail

output="${1:-files-dump.txt}"
ignore_dirs=("runs")

# Build the folder exclusion expression.
prune=()
for dir in "${ignore_dirs[@]}"; do
    if ((${#prune[@]})); then
        prune+=(-o)
    fi
    prune+=(-name "$dir")
done

find_args=(.)
if ((${#prune[@]})); then
    find_args+=(-type d '(' "${prune[@]}" ')' -prune -o)
fi

find_args+=(
    -type f
    '(' -iname '*.sh' -o -iname '*.py' -o -iname '*.txt' ')'
    ! -name 'dump_all_files.sh'
    ! -name 'files-dump.txt'
    -print0
)

# Overwrite the output file on every run.
while IFS= read -r -d '' file; do
    # Also exclude a custom output file and the running script.
    if [[ "$file" -ef "$output" || "$file" -ef "${BASH_SOURCE[0]}" ]]; then
        continue
    fi

    printf '\n===== %s =====\n' "$file"
    cat -- "$file"
    printf '\n'
done < <(find "${find_args[@]}") > "$output"