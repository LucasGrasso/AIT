#!/bin/bash
# CharacterTrajectories sweep: the full series (T = 1, each character read to its
# end), fixed prefixes, AIT over lambda, and the prefix model for the confidence
# threshold; then evaluation and figures.
# Resumable: a setting whose last model file exists is skipped.
#
#   bash experiments/run_chartraj.sh [runs]     (default 5; output in logs/chartraj.log)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

runs=${1:-5}
fixed_T=(0.4 0.55 0.7 1)  # three prefixes around where AIT stops, and the full series
lambdas=(0.01 0.03 0.1 0.3 0.7 2)  # about evenly spaced in log between 0.01 and 2
export XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p logs
log=logs/chartraj.log

train() {  # tag, args...
	local tag=$1; shift
	if [[ -f "results/chartraj/models/${tag}_run$((runs - 1)).eqx" ]]; then
		echo "=== $(date) skip $tag (done) ===" >>"$log"; return
	fi
	echo "=== $(date) $tag ===" >>"$log"
	uv run --no-sync python -m experiments.chartraj.run "$@" --runs "$runs" >>"$log" 2>&1
}

for T in "${fixed_T[@]}"; do train "node-T$T" --model node --T "$T"; done
for lam in "${lambdas[@]}"; do train "ait_$lam" --model ait --lam "$lam"; done
train prefix --model prefix
uv run --no-sync python -m experiments.chartraj.evaluate >>"$log" 2>&1
uv run --no-sync python -m scripts.plot_chartraj >>"$log" 2>&1
echo "=== $(date) sweep done ===" >>"$log"
