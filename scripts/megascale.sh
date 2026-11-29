#!/usr/bin/env bash
# Megascale zero-shot stability with ProteinMPNN (paper §5.3, Table 3): assets -> prepare -> score -> report.
# Writes results/megascale/{wild_types,per_wt_metrics,report}.json and tables.md; raw per-order
# scores go to results/megascale/cache/ (gitignored). score resumes from that cache if interrupted.
# Asset locations can be overridden: MEGASCALE_DIR (CSV + AlphaFold models), STABDDG_DIR (StaB-ddG clone).
# Every step refuses to overwrite an existing result; extra arguments (e.g. --overwrite) are passed to every step.
set -euo pipefail
cd "$(dirname "$0")/.."
MEGASCALE_DIR=${MEGASCALE_DIR:-data/megascale}
export STABDDG_DIR=${STABDDG_DIR:-data/StaB-ddG}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}   # memory only, not numerics
CSV=$MEGASCALE_DIR/Tsuboyama2023_Dataset2_Dataset3_20230416.csv
PDBS=$MEGASCALE_DIR/AlphaFold_model_PDBs
ZENODO=https://zenodo.org/records/7992926/files      # Tsuboyama et al. 2023, v2_230420
STABDDG_COMMIT=8a8109648448ea0994a219d1d9fd8a59ebfc82a7

# 1. External assets (fetched once), checked against the files behind the paper's numbers.
mkdir -p "$MEGASCALE_DIR"
if [[ ! -f $CSV ]]; then
  wget -nv -O "$MEGASCALE_DIR/Processed_K50_dG_datasets.zip" "$ZENODO/Processed_K50_dG_datasets.zip"
  echo "f7e8c553efee734cf161ee6f2b0a09cf  $MEGASCALE_DIR/Processed_K50_dG_datasets.zip" | md5sum -c
  unzip -j "$MEGASCALE_DIR/Processed_K50_dG_datasets.zip" \
    "Processed_K50_dG_datasets/Tsuboyama2023_Dataset2_Dataset3_20230416.csv" -d "$MEGASCALE_DIR"
fi
if [[ ! -d $PDBS ]]; then
  wget -nv -O "$MEGASCALE_DIR/AlphaFold_model_PDBs.zip" "$ZENODO/AlphaFold_model_PDBs.zip"
  echo "c29317a75f28d008b2718316995902ef  $MEGASCALE_DIR/AlphaFold_model_PDBs.zip" | md5sum -c
  unzip -q "$MEGASCALE_DIR/AlphaFold_model_PDBs.zip" "AlphaFold_model_PDBs/*" -d "$MEGASCALE_DIR"
fi
if [[ ! -d $STABDDG_DIR ]]; then
  git clone -q https://github.com/LDeng0205/StaB-ddG.git "$STABDDG_DIR"
  git -C "$STABDDG_DIR" checkout -q "$STABDDG_COMMIT"
fi
sha256sum -c <<EOF
0c7b2bf1f162122d83d5bb39b901cc446e436b5643684ca268f934be145d8398  $CSV
7af52d090172c230c7f0e9d21e02203f6b3a38b16db58d3c7a3960e0a9a6e31a  $STABDDG_DIR/model_ckpts/proteinmpnn.pt
EOF

# 2. The 337-WT filter -> results/megascale/wild_types.json (kept if present, so a rerun resumes step 3;
#    redone under --overwrite)
WILD_TYPES=${OMS_RESULTS_DIR:-results}/megascale/wild_types.json
[[ -f $WILD_TYPES && " $* " != *" --overwrite "* ]] || python -m experiments.megascale "$@" prepare --csv "$CSV" --pdb_dir "$PDBS"

# 3. Every mutant under 1 random + 20 per-mutant + 32 shared orders, L2R and top-prob (55 forwards per mutant).
python -m experiments.megascale --seed 0 "$@" score --csv "$CSV" --pdb_dir "$PDBS" \
  --weights "$STABDDG_DIR/model_ckpts/proteinmpnn.pt" --shared_seed 20260726 \
  --per_mutant_M 8 20 --shared_M 4 8 16 20 32 --tokens_per_batch 10000

# 4. Tables -> results/megascale/report.json, tables.md
python -m experiments.megascale "$@" report --n_boot 10000 --boot_seed 42
