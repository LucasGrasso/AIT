#!/bin/bash
# Re-measure the solver steps (tolerances 1e-3 to 1e-6), T, accuracy and field
# speed of the trained image models of Tables 2 (mnist) and 3 (cifar).
# Writes results/steps_{mnist,cifar}.csv.
#
#   bash experiments/measure_images.sh mnist|cifar
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export XLA_PYTHON_CLIENT_PREALLOCATE=false

case "${1:?usage: measure_images.sh mnist|cifar}" in
mnist)  # softplus field, no augmentation; speeds at t = 0 and 0.2 (Table 2)
	uv run --no-sync python -m scripts.measure_steps --dataset mnist --arch conv \
		node:node:0 ait:ait:0.001 ait:ait:0.01 --speed-times 0 0.2
	;;
cifar)  # name:model:lam[:t_max[:cap]]
	uv run --no-sync python -m scripts.measure_steps --dataset cifar --arch anode --augment 10 \
		node-anode-aug10:node:0 ait-anode-aug10-cap1.3:ait:0.1:1:1.3 \
		node-anode-aug10-ke0.33:node:0 ait-anode-aug10-ke0.33:ait:0.1 \
		node-anode-aug10-ke0.33-T0.75:node:0:0.75 node-anode-aug10-ke0.33-T0.5:node:0:0.5 \
		node-anode-aug10-ke0.33-T0.25:node:0:0.25
	;;
*)
	echo "unknown dataset: $1" >&2
	exit 1
	;;
esac
