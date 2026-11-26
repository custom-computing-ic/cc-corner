# Verification battery — run recipes (the venvs live outside the repo, so the
# interpreters are named here). The driver dispatches each check to its own
# interpreter, so it is launched under heterograph; it shells out to the alkaid
# venv for the alkaid-tier checks itself.
#
#   make all            # every check
#   make fold           # the fold-invariance group
#   make preservation   # model-free tier
#   make evaluation     # model-anchored (vs trained Keras) tier
#   make rtl            # a single check by name
#   make list
#
# Override interpreters:  make all HETERO_PY=python3.12 ALKAID_PY=/path/to/python

HETERO_PY ?= python
ALKAID_PY ?= $(HOME)/.venvs/alkaid/bin/python
REPO      := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
export ALKAID_PYTHON = $(ALKAID_PY)

RUN = cd $(REPO) && $(HETERO_PY) -m evaluation

.PHONY: help all list preservation evaluation fold correctness formal generality \
        fold_synthetic fold_network fold_scale fold_transformer fold_equiv carve_emit \
        correctness_py rtl fold_network_keras fold_network_da

help:
	@echo "targets: all list preservation evaluation fold correctness formal generality"
	@echo "         + any check name (e.g. make rtl).  formal needs oss-cad-suite sourced."

list:          ; $(RUN) --list
all:           ; $(RUN) --all
preservation:  ; $(RUN) --tier preservation
evaluation:    ; $(RUN) --tier evaluation
fold:          ; $(RUN) --group fold
correctness:   ; $(RUN) --group correctness
formal:        ; $(RUN) --group formal
generality:    ; $(RUN) --group generality

# per-check targets (make <check-name>); `correctness` maps to its group above
fold_synthetic fold_network fold_scale fold_transformer fold_equiv carve_emit \
correctness_py rtl fold_network_keras fold_network_da:
	$(RUN) $@
