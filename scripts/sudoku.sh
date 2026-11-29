#!/usr/bin/env bash
# Sudoku (paper Sec. 5.2, App. C, E): train the MDM, run every evaluation, write tables and figures.
# Ordered and unattended. Every step refuses to overwrite an existing result; extra arguments
# (e.g. --overwrite) are passed to every step that writes a result.
set -euo pipefail
cd "$(dirname "$0")/.."
run() { python -m experiments.sudoku "$@"; }

run train "$@"                                     # checkpoints/mdm_sudoku.pt + training curve

# Single-order baselines and compute-matched beam search (deterministic; n=150 at hints 25/28/31).
run eval --method top_prob "$@"
run eval --method top_prob_margin "$@"
for B in 1 16; do run eval --method l2r --B "$B" "$@"; done
for B in 1024 2560; do run eval --method beam --B "$B" "$@"; done

# OMS-bon (Algorithm 2) and single-order best-of-N (M=1). Several --M values score the same pools.
# Compute-matched main table (n=150, hints 25/28/31) and its seed replication.
run eval --method oms --N 512 --M 1 4 16 "$@"
run eval --method oms --N 2560 --M 1 "$@"
for SEED in 11 12 13; do
  run eval --method oms --N 128 --M 1 4 --seed "$SEED" "$@"
  run eval --method oms --N 1024 --M 1 4 --seed "$SEED" "$@"
done
for SEED in 12 13; do run eval --method oms --N 512 --M 1 4 --seed "$SEED" "$@"; done

# App. C compute scaling and the M ablation (hint 28, n=100).
for N in 32 64 256 512 1024; do run eval --method oms --hints 28 --n 100 --N "$N" --M 1 4 16 "$@"; done
run eval --method oms --hints 28 --n 100 --N 128 --M 1 2 4 8 16 32 "$@"

# App. C ablations (hint 28, N=128, n=100, M=4).
ABL=(--method oms --hints 28 --n 100 --N 128 --M 4)
run eval "${ABL[@]}" --proposal random "$@"
run eval "${ABL[@]}" --select argmax_log_w "$@"
for TAU in 0.3 0.5 1.0 1.5; do run eval "${ABL[@]}" --tau "$TAU" "$@"; done

# Order disagreement eps / Delta / M_emp on OMS-bon pools (hint 28, N=128, n=60, S=256 orders).
run epsilon "$@"

run time "$@"                                      # App. C wall-clock table; run on an otherwise idle GPU
run report                                         # results/sudoku/tables.md, results/figures/sudoku_training_curve.png
