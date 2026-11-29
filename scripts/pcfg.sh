#!/usr/bin/env bash
# PCFG family: Sec. 3.2 (Fig. 1), Sec. 5.1 (Table 1), App. beam width / training curves, eps/Delta, model fit.
# Trains checkpoints/mdm_hard.pt, writes results/pcfg/*.json, tables.md and results/figures/pcfg_*.png.
# Extra arguments (e.g. --overwrite) are passed to every step that writes a result.
set -euo pipefail
cd "$(dirname "$0")/.."
run() { python -m experiments.pcfg "$@"; }

run train "$@"                          # seed 42, data seed 42
run phenomenon --beam_width 48 "$@"     # Fig. 1; prompt seed 7, order seed 11
run phenomenon --beam_width 96 "$@"     # App. "Beam-width sensitivity"
run rerank "$@"                         # Table 1; scoring-order seeds 23 7 42 1 2026
run epsilon "$@"                        # eps/Delta/M; seed 11
run fit "$@"                            # model fit; seed 0
run report
