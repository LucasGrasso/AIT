# make setup [CUDA=1]
# make test
# make train|plot|reproduce [EXP_NAME]   (default: g1 g2 reveal)
# make format [SENTENCES=0]
# make paper
# make arxiv
#
# Experiments and their plots are defined in experiments/resolve_experiment.sh.
# train runs the NODE and the AIT lambda sweep; for g1 also the AIT ablation
# (endpoint readout, with and without time input) and SAIT. plot draws the
# figures and, for g1, prints the ablation table and the rescaling measurement.
# reveal is the neural CDE experiment (experiments/run_reveal.sh): its training
# takes hours on a CPU; plot evaluates, diagnoses, draws plots/reveal.png and
# prints the paper's tables.
# format runs latexindent (tlmgr install latexindent) on paper/**/*.tex with
# .latexindent.yaml; SENTENCES=0 only indents and keeps the line breaks.
# paper builds paper/aitnode.pdf with latexmk, using the figures in plots/.
# arxiv builds the paper, then build/arxiv.zip (sources, .bbl, figures) and
# checks that it compiles on its own, as arXiv does.

SENTENCES ?= 1

TARGETS := setup test train plot reproduce format paper arxiv
EXTRA := $(filter-out $(TARGETS),$(MAKECMDGOALS))
EXPS := $(or $(EXTRA),g1 g2 reveal)

.PHONY: $(TARGETS) $(EXTRA)
.NOTPARALLEL:

setup:
	uv sync $(if $(filter 1,$(CUDA)),--extra cuda)

test:
	uv run --no-sync python -m pytest -q tests

train:
	set -e; for e in $(EXPS); do \
		if [ $$e = reveal ]; then bash experiments/run_reveal.sh train; continue; fi; \
		bash experiments/run_node.sh $$e; bash experiments/run_ait.sh $$e; \
		if [ $$e = g1 ]; then \
			bash experiments/run_ablation.sh g1; bash experiments/run_ablation.sh g1 notime; \
			bash experiments/run_sait.sh g1; \
		fi; \
	done

plot:
	set -e; for e in $(EXPS); do \
		if [ $$e = reveal ]; then bash experiments/run_reveal.sh plots; else bash experiments/run_plot.sh $$e; fi; \
	done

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
