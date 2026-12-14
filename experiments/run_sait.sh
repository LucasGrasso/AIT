#!/bin/bash
# SAIT (Stochastic AIT) on the annuli task, written to results/sait and
# models/sait: one setting (prior rate 2, KL weight 0.01; SAIT has no time
# penalty), 10 runs of 100 epochs, the same seeds as AIT.
# Usage: bash experiments/run_sait.sh g1
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/resolve_experiment.sh"

resolve_experiment "$1" || exit 1
echo "=== SAIT: $module ==="
uv run --no-sync python -m "$module" --model sait --prior-rate 2 --beta 0.01 "${ARGS[@]}"
