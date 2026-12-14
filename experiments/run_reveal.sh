#!/bin/bash
# The delayed-reveal experiment (experiments/reveal): neural CDE classifiers
# with fixed prefixes, AIT over lambda, the prefix model behind the confidence
# threshold, SAIT, and SAIT's halting unit trained alone on the prefix model's
# frozen classifier (with the cross-entropy and with the 0-1 error), 5 runs of
# each; then the evaluation, the diagnostics and the figure.
#
#   bash experiments/run_reveal.sh train      train every setting (hours on a CPU);
#                                             a setting whose last model exists is skipped
#   bash experiments/run_reveal.sh plots      evaluate, diagnose, draw plots/reveal.png and
#                                             print the paper's tables
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

runs=5
py() { uv run --no-sync python -m "$@"; }
train() {  # tag, args...
  local tag=$1; shift
  if [[ -f "models/reveal/${tag}_run$((runs - 1)).eqx" ]]; then
    echo "=== $tag: done, skipped ==="; return
  fi
  echo "=== $tag ==="
  py experiments.reveal.reveal "$@" --runs "$runs"
}

case "${1:-}" in
  train)
    for T in 0.3 0.5 0.7 0.9 1; do train "node-T$T" --model node --T "$T"; done
    for lam in 0.01 0.03 0.1 0.3 0.7 2; do train "ait_$lam" --model ait --lam "$lam"; done
    train prefix --model prefix
    train sait-r8-b0.1 --model sait --prior-rate 8 --beta 0.1
    train sait-r16-b0.01 --model sait --prior-rate 16 --beta 0.01
    train sait-r24-b0.1 --model sait --prior-rate 24 --beta 0.1
    # SAIT's halting unit alone, on the frozen classifier of the prefix model
    for rb in "8 0.1" "16 0.01"; do
      set -- $rb
      train "sait-frozen-r$1-b$2-conf" --model sait --freeze-classifier --conf-input \
        --prior-rate "$1" --beta "$2"
      train "sait-frozen-err-r$1-b$2-conf" --model sait --freeze-classifier --conf-input \
        --hazard-loss error --prior-rate "$1" --beta "$2"
    done
    ;;
  plots)
    py experiments.reveal.evaluate
    py experiments.reveal.diagnose
    py scripts.plot_reveal
    py scripts.reveal_tables
    ;;
  *)
    sed -n '2,12p' "$0" >&2; exit 1
    ;;
esac
