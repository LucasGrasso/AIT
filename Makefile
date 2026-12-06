# make setup [CUDA=1]
# make train|plot|reproduce [EXP_NAME]   (default: g1 g2)
# make format [SENTENCES=0]
# make paper
# make arxiv
#
# Experiments and their plots are defined in experiments/resolve_experiment.sh.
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
	set -e; for e in $(EXPS); do bash experiments/run_node.sh $$e; bash experiments/run_ait.sh $$e; done

plot:
	set -e; for e in $(EXPS); do bash experiments/run_plot.sh $$e; done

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
