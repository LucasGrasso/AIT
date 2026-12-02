#!/bin/bash
# Annuli ablation of AIT's two ingredients, written to results/ablation and
# models/ablation (the main results are untouched).
#   B  fixed time, mean-field readout, no halting event   (A is not capped at 1)
#   C  halting event, endpoint readout
# Pass "notime" as a second argument to repeat C with f and h not seeing t.
# Usage: bash experiments/run_ablation.sh g1 [notime]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/resolve_experiment.sh"

resolve_experiment "$1" || exit 1
extra=()
if [[ "${2:-}" == "notime" ]]; then
  extra=(--no-time-dependent)
else
  echo "=== B: fixed time, mean field: $module ==="
  uv run --no-sync python -m "$module" \
	--model ait --readout meanfield --fixed-time --lam 0 "${ARGS[@]}"
fi

for lam in "${lambdas[@]}"; do
  echo "=== C: halting event, endpoint readout, lambda = $lam ${extra[*]:-} ==="
  uv run --no-sync python -m "$module" \
	--model ait --readout endpoint --lam "$lam" "${extra[@]}" "${ARGS[@]}"
done
