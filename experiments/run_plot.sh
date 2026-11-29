#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/resolve_experiment.sh"

resolve_experiment "$@" || exit 1

for plot in "${plots[@]}"; do
  echo "=== $plot: $tag ==="
  uv run --no-sync python -m "scripts.$plot" "$tag"
done
