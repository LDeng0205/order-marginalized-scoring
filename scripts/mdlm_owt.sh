#!/usr/bin/env bash
# MDLM-OWT (kuleshov-group/mdlm-owt): every result, table and figure, in order. Needs one CUDA GPU
# (< 8 GB) and network access on the first run (pinned model, tokenizer and WikiText-103 file).
# Pass --overwrite to replace existing result files.
set -euo pipefail
cd "$(dirname "$0")/.."
run() { python -m experiments.mdlm_owt "$@"; }

run phenomenon --beam_width 96 "$@"     # §3.3, Fig. 2
run phenomenon --beam_width 192 "$@"    # App. D, beam-width table
run rescore "$@"                        # App. D, beam width on a common pool (b96 + b192)
run epsilon "$@"                        # eps / Delta / M on the b96 pools (not in the paper)
run infill "$@"                         # §5.4, Table 4: text infilling; the true-span order test
run report                              # results/mdlm_owt/tables.md, results/figures/mdlm_owt_phenomenon.png
