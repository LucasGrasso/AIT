resolve_experiment() {
  if [[ $# -lt 1 ]]; then
    echo "Usage: experiment required" >&2
    return 1
  fi
  case "$1" in
    mnist)  # Table 2; CIFAR-10 (Table 3) is run by run_cifar.sh
		module="experiments.images.run"
		ARGS=(--dataset "$1" --epochs 50 --batch-size 256 --t-max 1.0 --seed 42 --runs 3)
		lambdas=(0.001 0.01)
		tag="$1"
		plots=(plot_experiments)
		;;
    g[1-9])
		module="experiments.annuli.annuli"
		ARGS=(--dim "${1#g}" --epochs 100 --batch-size 256 --t-max 1.0 --seed 42 --runs 10)
    lambdas=(0.0001 0.001 0.01 0.1)
		tag="annuli${1#g}d"
		plots=(plot_experiments)
		# halting maps need a 2D input
		if [[ "$1" == g2 ]]; then plots+=(plot_halting_map); fi
		;;
    *)
      echo "Unknown experiment: $1" >&2
      return 1
      ;;
  esac
}