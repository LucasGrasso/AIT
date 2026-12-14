#!/bin/bash
# Annuli ablation of AIT, written to results/ablation and models/ablation (the
# main results are untouched): the halting event with the endpoint readout.
# Pass "notime" as a second argument to repeat it with f and h not seeing t.
# Usage: bash experiments/run_ablation.sh g1 [notime]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/resolve_experiment.sh"

resolve_experiment "$1" || exit 1
extra=()
if [[ "${2:-}" == "notime" ]]; then
  extra=(--no-time-dependent)
fi

for lam in "${lambdas[@]}"; do
  echo "=== halting event, endpoint readout, lambda = $lam ${extra[*]:-} ==="
  uv run --no-sync python -m "$module" \
	--model ait --readout endpoint --lam "$lam" "${extra[@]}" "${ARGS[@]}"
done
