#!/bin/bash
# CIFAR-10 settings of Table 3: ANODE (p = 10), AIT with a speed cap, RNODE
# (kinetic penalty) at T = 1, 0.75, 0.5, 0.25, and AIT with the kinetic penalty.
# 10 epochs, 1 run each. Finished runs are checkpointed in results/checkpoints/,
# so rerunning skips them. Steps at several tolerances: measure_images.sh cifar.
#
#   bash experiments/run_cifar.sh        (output appended to logs/cifar.log)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ -z "${INHIBITED:-}" ]] && command -v systemd-inhibit >/dev/null; then
	INHIBITED=1 exec systemd-inhibit --what=sleep:idle --who=ait --why="training cifar" bash "$0" "$@"
fi

mkdir -p logs
log=logs/cifar.log
export XLA_PYTHON_CLIENT_PREALLOCATE=false
common=(--dataset cifar --arch anode --augment 10 --epochs 10 --batch-size 256 --seed 42 --runs 1)

train() {  # args...
	echo "=== $(date) | $* ===" >>"$log"
	uv run --no-sync python -m experiments.images.run "${common[@]}" "$@" >>"$log" 2>&1
}

train --model node --lam 0
train --model ait --lam 0.1 --cap 1.3
for T in 1 0.75 0.5 0.25; do train --model node --lam 0 --mu 0.33 --t-max "$T"; done
train --model ait --lam 0.1 --mu 0.33
echo "=== $(date) | done ===" >>"$log"
