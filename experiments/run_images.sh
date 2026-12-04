#!/bin/bash
# Train (or resume) the image experiment: the NODE baseline, then AIT for every
# lambda in resolve_experiment.sh. Finished runs are checkpointed in
# results/checkpoints/, so rerunning this skips them; at most the run that was
# in progress is lost. Keeps the machine from sleeping while it runs.
#
#   bash experiments/run_images.sh mnist [node|ait|all]     # foreground
#   nohup bash experiments/run_images.sh mnist > /dev/null 2>&1 &   # background
#
# Output is appended to logs/<dataset>.log.
set -euo pipefail

dataset=${1:?usage: run_images.sh mnist|cifar [node|ait|all]}
which=${2:-all}
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ -z "${INHIBITED:-}" ]] && command -v systemd-inhibit >/dev/null; then
	INHIBITED=1 exec systemd-inhibit --what=sleep:idle --who=ait \
		--why="training $dataset" bash "$0" "$@"
fi

mkdir -p logs
log="logs/$dataset.log"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
echo "=== $(date) | run_images.sh $dataset $which ===" >>"$log"
if [[ "$which" == node || "$which" == all ]]; then
	bash experiments/run_node.sh "$dataset" >>"$log" 2>&1
fi
if [[ "$which" == ait || "$which" == all ]]; then
	bash experiments/run_ait.sh "$dataset" >>"$log" 2>&1
fi
echo "=== $(date) | done ===" >>"$log"
