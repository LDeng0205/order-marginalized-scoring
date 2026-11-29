#!/usr/bin/env bash
# Regenerate every result, table and figure in the paper from scratch, in order, then check that the
# regenerated files match the committed ones in results/ (JSON: config + result; other files: bytes).
#   bash reproduce.sh                 # writes to reproduced/ (run from a fresh clone: train refuses to
#                                     # overwrite existing checkpoints/ unless given --overwrite)
#   OMS_RESULTS_DIR=results bash reproduce.sh --overwrite   # regenerate results/ in place
# Each family script can also be run on its own (scripts/*.sh).
set -euo pipefail
cd "$(dirname "$0")"
export OMS_RESULTS_DIR=${OMS_RESULTS_DIR:-$PWD/reproduced}
python -m pytest -q tests
bash scripts/pcfg.sh "$@"
bash scripts/sudoku.sh "$@"
bash scripts/mdlm_owt.sh "$@"
bash scripts/megascale.sh "$@"
if [[ $(realpath "$OMS_RESULTS_DIR") != $(realpath results) ]]; then
  python -m oms.utils compare results "$OMS_RESULTS_DIR"
fi
