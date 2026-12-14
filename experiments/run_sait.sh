#!/bin/bash
# SAIT (Stochastic AIT) on the annuli task, written to results/sait and
# models/sait: prior rates 1, 2, 4 and 8 with KL weight 0.01 (SAIT has no time
# penalty; the prior rate sets its time scale), 10 runs of 100 epochs each, the
# same seeds as AIT. A rate whose results already exist is skipped.
# Usage: bash experiments/run_sait.sh g1
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/resolve_experiment.sh"

resolve_experiment "$1" || exit 1
for r in 1 2 4 8; do
  if [[ -f "results/sait/sait-r$r-b0.01_$tag.csv" ]]; then
    echo "=== SAIT, prior rate $r: done, skipped ==="
    continue
  fi
  echo "=== SAIT, prior rate $r: $module ==="
  uv run --no-sync python -m "$module" --model sait --prior-rate "$r" --beta 0.01 "${ARGS[@]}"
done
