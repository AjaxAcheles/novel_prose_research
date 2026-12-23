#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$project_dir/runs/logs"
command=("$project_dir/harness2/.venv/bin/harness2" --bench novel_prose --substrate cx --k 1 --split dev --modes parallel,sequential --workers 1 --continuous)
if [[ "${1:-}" == "--dry-run" ]]; then
    cd "$project_dir"
    exec "${command[@]}" --dry-run
fi
exec systemd-run --user --unit=prose-harness --collect --working-directory="$project_dir" --property="StandardOutput=append:$project_dir/runs/logs/prose-harness.log" --property=StandardError=inherit --setenv="PATH=$PATH" "${command[@]}"
