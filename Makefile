# make setup [CUDA=1]
# make train|plot|reproduce [EXP_NAME]   (default: g1 g2)
#
# Experiments and their plots are defined in experiments/resolve_experiment.sh.

TARGETS := setup train plot reproduce
EXTRA := $(filter-out $(TARGETS),$(MAKECMDGOALS))
EXPS := $(or $(EXTRA),g1 g2)

.PHONY: $(TARGETS) $(EXTRA)
.NOTPARALLEL:

setup:
	uv sync $(if $(filter 1,$(CUDA)),--extra cuda)

train:
	set -e; for e in $(EXPS); do bash experiments/run_node.sh $$e; bash experiments/run_ait.sh $$e; done

plot:
	set -e; for e in $(EXPS); do bash experiments/run_plot.sh $$e; done

reproduce: train plot

# EXP_NAME reaches make as an extra goal: ignore it, but fail if given alone.
$(EXTRA):
	@$(if $(filter $(TARGETS),$(MAKECMDGOALS)),:,echo 'Unknown target: $@' >&2; exit 1)
