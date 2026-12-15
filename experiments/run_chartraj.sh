#!/bin/bash
# CharacterTrajectories (experiments/chartraj): neural CDE classifiers with
# fixed prefixes, AIT over lambda, the prefix model behind the confidence
# threshold, and SAIT over its prior rate and KL weight (plus the hazard that
# sees the classifier's confidence), 5 runs of each; then the evaluation and the
# figure. The data go in .data/chartraj/raw/ (see experiments/chartraj/data.py).
#
#   bash experiments/run_chartraj.sh train      train every setting (hours on a CPU);
#                                               a setting whose last model exists is skipped
#   bash experiments/run_chartraj.sh plots      evaluate and draw plots/chartraj*.png
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

runs=5
py() { uv run --no-sync python -m "$@"; }
train() {  # tag, args...
  local tag=$1; shift
  if [[ -f "models/chartraj/${tag}_run$((runs - 1)).eqx" ]]; then
    echo "=== $tag: done, skipped ==="; return
  fi
  echo "=== $tag ==="
  py experiments.chartraj.chartraj "$@" --runs "$runs"
}

case "${1:-}" in
  train)
    for T in 0.4 0.55 0.7 1; do train "node-T$T" --model node --T "$T"; done
    for lam in 0.01 0.03 0.1 0.3 0.7 2; do train "ait_$lam" --model ait --lam "$lam"; done
    train prefix --model prefix
    for r in 1 2 4 8 16 24; do
      for b in 0.01 0.1; do train "sait-r$r-b$b" --model sait --prior-rate "$r" --beta "$b"; done
    done
    train sait-r2-b0.01-conf --model sait --prior-rate 2 --beta 0.01 --conf-input
    ;;
  plots)
    py experiments.chartraj.evaluate
    py scripts.plot_chartraj
    ;;
  *)
    sed -n '2,10p' "$0" >&2; exit 1
    ;;
esac
