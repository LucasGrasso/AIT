# make setup [CUDA=1]
# make train|plot|reproduce [EXP_NAME]   (default: g1 g2)
#   EXP_NAME: g<dim> (annuli, dim 1-9), mnist, cifar, chartraj
# make format [SENTENCES=0]
# make paper
# make arxiv
#
# Annuli and MNIST settings are in experiments/resolve_experiment.sh; cifar and
# chartraj have their own scripts (run_cifar.sh, run_chartraj.sh). For mnist and
# cifar, plot re-measures solver steps (measure_images.sh); for chartraj it
# evaluates the models and draws the figures.
# format runs latexindent (tlmgr install latexindent) on paper/**/*.tex with
# .latexindent.yaml; SENTENCES=0 only indents and keeps the line breaks.
# paper builds paper/aitnode.pdf with latexmk, using the figures in plots/.
# arxiv builds the paper, then build/arxiv.zip (sources, .bbl, figures) and
# checks that it compiles on its own.

SENTENCES ?= 1

TARGETS := setup train plot reproduce format paper arxiv
EXTRA := $(filter-out $(TARGETS),$(MAKECMDGOALS))
EXPS := $(or $(EXTRA),g1 g2)

.PHONY: $(TARGETS) $(EXTRA)
.NOTPARALLEL:

setup:
	uv sync $(if $(filter 1,$(CUDA)),--extra cuda)

train:
	set -e; for e in $(EXPS); do case $$e in \
		mnist) bash experiments/run_images.sh mnist ;; \
		cifar) bash experiments/run_cifar.sh ;; \
		chartraj) bash experiments/run_chartraj.sh ;; \
		*) bash experiments/run_node.sh $$e; bash experiments/run_ait.sh $$e ;; \
	esac; done

plot:
	set -e; for e in $(EXPS); do case $$e in \
		mnist|cifar) bash experiments/measure_images.sh $$e ;; \
		chartraj) uv run --no-sync python -m experiments.chartraj.evaluate; \
			uv run --no-sync python -m scripts.plot_chartraj ;; \
		*) bash experiments/run_plot.sh $$e ;; \
	esac; done

reproduce: train plot

format:
	set -e; for f in $$(find paper -name '*.tex'); do latexindent -s -wd -g=/dev/null $(if $(filter 1,$(SENTENCES)),-m) -l=.latexindent.yaml "$$f"; done

# -cd runs inside paper/, which the relative figure and section paths expect.
paper:
	latexmk -cd -pdf -interaction=nonstopmode -halt-on-error paper/aitnode.tex

arxiv: paper
	bash scripts/make_arxiv.sh

# EXP_NAME reaches make as an extra goal: ignore it, but fail if given alone.
$(EXTRA):
	@$(if $(filter $(TARGETS),$(MAKECMDGOALS)),:,echo 'Unknown target: $@' >&2; exit 1)
