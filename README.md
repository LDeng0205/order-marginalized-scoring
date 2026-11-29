# Order-Marginalized Scoring for Any-Order Autoregressive Models

Code for the NeurIPS 2026 paper by Arthur Deng and Sebastian Thrun. An any-order autoregressive
model (or masked diffusion model) assigns a sequence x a log-probability log p_σ(x) under every
decoding order σ, and these disagree. **Order-Marginalized Scoring (OMS)** scores x by a Monte-Carlo
estimate of μ̃(x) = E_σ log p_σ(x) over M random orders (`oms/orders.py`). It is used to rerank a
fixed candidate pool (OMS-rerank) and inside a stochastic best-of-N decoder (OMS-bon).

`bash reproduce.sh` regenerates every number, table and figure in the paper from scratch, in order,
with fixed seeds. Every result file records its full config, seeds and provenance. The trained PCFG and
Sudoku checkpoints are attached to the release (see "Pretrained checkpoints").

## Quick start

    pip install -e ".[test]"        # pinned versions, see pyproject.toml
    python -m pytest -q tests       # fast CPU tests
    bash reproduce.sh               # tests, every family in order into reproduced/, then compare with results/

`reproduce.sh` writes everything to `reproduced/` (set `OMS_RESULTS_DIR` to change this). It then runs
`python -m oms.utils compare results reproduced`, which lists every file that differs from the committed
results. Run it from a fresh clone: `train` refuses to overwrite an existing checkpoint in `checkpoints/`.

Each family script can also be run on its own. In a clone, `results/` already holds every output, so pass
`--overwrite` (or set `OMS_RESULTS_DIR`) to rerun a step:

| Family | Paper | Script | External assets |
|---|---|---|---|
| PCFG | §3.2, Fig. 1; §5.1, Table 1; App. D, E | `scripts/pcfg.sh` | none (data generated in closed form) |
| Sudoku | §5.2, Table 2; App. C, E | `scripts/sudoku.sh` | none (puzzles generated) |
| MDLM-OWT | §3.3, Fig. 2; §5.4, Table 4; App. D, E | `scripts/mdlm_owt.sh` | Hugging Face: MDLM-OWT, GPT-2 tokenizer, WikiText-103 (pinned revisions) |
| Megascale | §5.3, Table 3; App. E | `scripts/megascale.sh` | Zenodo Megascale data and AlphaFold backbones; StaB-ddG (ProteinMPNN code and weights) |

All experiments need one CUDA GPU; we used an RTX 5090 (32 GB). `reproduce.sh` takes about 3 h 40 min
on an idle RTX 5090, plus the asset downloads. Peak memory and runtime are given per family below.

## Pretrained checkpoints

The two MDMs trained for the paper are attached to the
[v1.0.0 release](https://github.com/LDeng0205/order-marginalized-scoring/releases/tag/v1.0.0). `train` recreates them
bit for bit on our stack (see "Exact reproduction"), so downloading them is optional:

    mkdir -p checkpoints
    wget -P checkpoints https://github.com/LDeng0205/order-marginalized-scoring/releases/download/v1.0.0/mdm_hard.pt
    wget -P checkpoints https://github.com/LDeng0205/order-marginalized-scoring/releases/download/v1.0.0/mdm_sudoku.pt

| file | model | sha256 |
|---|---|---|
| `mdm_hard.pt` | PCFG MDM, 201,344 parameters | `566e1fada535cb0a6e0cb5106dd960df0e7fecf89dc7d2f9d4d83b4f0c5a990e` |
| `mdm_sudoku.pt` | Sudoku MDM, 805,120 parameters | `e94b2e1a77d02c0a84ffadadfbf4615d04c15ee6d635d819f4ea363057cad6e0` |

With the files in `checkpoints/`, every step after `train` in `scripts/pcfg.sh` and `scripts/sudoku.sh`
runs without training.

## Layout

    oms/            library
      utils.py        setup(seed), result I/O with provenance, same_result, compare (python -m oms.utils compare A B)
      models.py       MDM transformers (PCFG, Sudoku)
      orders.py       random orders, log p_sigma under a batch of orders, fixed-order beam search
      stats.py        bootstrap SE/CI, exact McNemar, empirical M (orders needed to fix the winner)
      pcfg.py sudoku.py mdlm.py megascale.py   per-family logic
    experiments/    one entry point per family, with argparse subcommands; defaults are the paper's settings
    scripts/        the exact command sequence per family; reproduce.sh runs them all
    results/        one JSON per run (config + result + timing + provenance), tables.md per family, figures/
    tests/          CPU tests

## Exact reproduction

- **Seeds.** Every entry point calls `oms.utils.setup(seed)`. It seeds `random`, NumPy and torch, and
  turns on `torch.use_deterministic_algorithms(True)` (with `CUBLAS_WORKSPACE_CONFIG=:4096:8`). It also
  disables cuDNN benchmarking and TF32. Each family section lists its seeds, and the defaults are the
  paper's values. Every seed is also stored in each result file's `config`.
- **Result files.** `oms.utils.save_result` writes `{config, result, timing, meta}`, where `meta` is the
  git commit, dirty flag, argv and library, CUDA and GPU versions. It refuses to overwrite an existing
  file unless `--overwrite` is passed. `oms.utils.same_result(a, b)` compares `config` and `result`,
  which is the check we use for bitwise reproduction. The commits recorded in the committed `results/`
  belong to the development history, which is not part of this repository.
- **Scope of "bit for bit".** We ran `reproduce.sh` from a fresh clone of the release code on the
  machine that produced `results/`: an RTX 5090, driver 580.178.04, CUDA 12.8, Python 3.13.11 and the
  versions in `pyproject.toml`. The compare reported every file identical, and both retrained
  checkpoints matched byte for byte. After switching the PCFG and Sudoku training loss to the NELBO
  (see their sections) we regenerated both families, then reran `scripts/pcfg.sh` and the Sudoku
  `train` and two `eval` steps the same way: both checkpoints matched byte for byte and every rerun
  result was identical. The compare checks a result JSON's `config` and `result` (`meta`
  and `timing` differ between runs) and every other file byte for byte.
  Another GPU model, driver or library version can change low-order floating-point bits. Through
  ties in argmax or beam search, that can occasionally change a discrete outcome.
- **Random orders are device dependent.** `oms.orders.random_orders` draws on the device it is given,
  and the CPU and CUDA generators produce different orders from the same seed. The paper's runs draw on
  CUDA, so a CPU-only run gives different (equally valid) numbers.
- **Checkpoints.** The PCFG and Sudoku models are retrained by `train` in deterministic mode, which
  recreates the released checkpoints bit for bit on the same stack. The version of the paper submitted
  for review used earlier checkpoints, trained with a 1/(1−t) loss weight instead of the NELBO weight
  1/t. The published paper reports the numbers of the NELBO-trained models in this repository.

## Experiments

### PCFG: per-order modes disagree (§3.2, Fig. 1) and OMS-rerank recovers the data mode (§5.1, Table 1)

A 16-topic latent-mixture PCFG over length-24 sequences (|V| = 60) whose likelihood, and hence the
exact data mode given a prompt, is available in closed form (`oms/pcfg.py`; the mode is certified by
branch-and-bound). A 201,344-parameter MDM is trained on 40k samples. Per-order beam search on 128
length-4 prompts x 16 orders gives each prompt's candidate pool; OMS-rerank scores the pool under
M shared random orders.

    bash scripts/pcfg.sh            # add --overwrite to replace existing outputs

| step | reproduces | output (`results/pcfg/`) |
|---|---|---|
| `train` | App. "PCFG MDM training", training curve | `checkpoints/mdm_hard.pt`, `train_seed42_dseed42.json` |
| `phenomenon --beam_width 48` | §3.2, Fig. 1 | `phenomenon_beam48_pseed7_oseed11.json` |
| `phenomenon --beam_width 96` | App. "Beam-width sensitivity", search errors | `phenomenon_beam96_pseed7_oseed11.json` |
| `rerank` | Table 1 (M = 1..32, oracle, paired CIs) | `rerank_beam48_pseed7_oseed11_seeds23-7-42-1-2026.json` |
| `epsilon` | ε, Δ_top, empirical M (S = 256 orders) | `epsilon_beam48_pseed7_oseed11_S256_seed11.json` |
| `fit` | order-averaged model NLL vs exact NLL (val, test) | `fit_M16_seed0_dseed42.json` |
| `report` | every number above with its source | `tables.md`, `results/figures/pcfg_{phenomenon,training_curve}.png` |

Seeds (defaults = paper): data 42, training 42, prompts 7, beam orders 11, Table 1 scoring orders
23 7 42 1 2026, ε 11, fit 0.

The model is trained on the masked-diffusion NELBO: the summed cross-entropy of the masked
positions, weighted by 1/t at mask rate t. For a denoiser without time input, as here, its
expectation is −μ̃, so the validation curve estimates −μ̃ (nats/seq), a likelihood bound.

Runtime: about 2 min on an idle RTX 5090; every step needs < 2 GB of GPU memory.

### Sudoku: OMS-bon (§5.2, Table 2; App. compute scaling and ablations)

An 805,120-parameter MDM (4 layers, d=128, 4 heads, FFN 512; output head tied to the token embedding)
is trained on 10,000 solved grids generated by validity-preserving permutations of a base grid. It is
evaluated on unique-solution puzzles at 25/28/31 hints, made by greedy hint reduction (uniqueness is
checked by a complete backtracking search that stops at 2 solutions).

    bash scripts/sudoku.sh          # train, every eval cell, epsilon, time, report

- **Compute-matched main table (Table 2).** Covers:
  - deterministic baselines: top-prob, top-prob-margin, L2R greedy and L2R beam-16;
  - single-order best-of-N (M=1) at N=1024/2560;
  - beam search over the top-prob order at B=1024/2560;
  - OMS-bon at N=128/512 with M=4, plus M=16 at N=512.

  Each cell reports its measured forward passes next to the formula N·(T−h) + U·M·T, and the table
  includes paired exact McNemar tests.
- **Seed replication:** eval seeds 11/12/13 for the main OMS-bon and M=1 cells.
- **Appendix:**
  - compute scaling (N=32..1024; M=1/4/16);
  - the M ablation (M=1..32 on identical pools);
  - component ablations: random-σ proposal, argmax log-weight selection, τ.
- **Order disagreement:** ε̂, Δ_top and M_emp on OMS-bon candidate pools.
- **Training curve (App.).**
- **Qualitative-claims check:** one row per Sudoku claim in the paper, with explicit criteria.

OMS-bon is Algorithm 2: N independent stochastic top-prob rollouts at temperature τ = 0.7, deduplicated,
then reranked by μ̃ estimated with M random orders shared by all candidates. Several `--M` values score
the same candidate pool.

Seeds (defaults = paper; all are recorded in every result file):

| seed | controls |
|---|---|
| `train --seed 42` | initialisation, masking, batch order |
| `--data_seed 0` | training grids; validation grids use `data_seed + 1` |
| `--val_bank_seed 2026` | the fixed validation (t, mask) bank |
| `--gen_seed 42` | puzzles, from a fresh generator per hint level |
| `eval --seed 11` | token sampling and the M scoring orders |

OMS-bon re-seeds torch with the eval seed at every puzzle.

The training loss is the same NELBO (weight 1/t) as for the PCFG, divided by T = 81, so the
validation curve estimates −μ̃/T (nats/token).

**Outputs.**
- `results/sudoku/<cell>.json`: one file per cell, named by its parameters. Each holds the config
  (every seed, plus the checkpoint's weight hash) and the per-puzzle outcomes used by paired tests:
  exact match, forward passes and number of unique candidates.
- `results/sudoku/epsilon_*.{json,npz}`: per-order log-likelihoods of every pool.
- `results/sudoku/tables.md`: every Sudoku number with its source file, plus the claims check.
- `results/figures/sudoku_training_curve.png`.

**Checkpoint.** The numbers come from the checkpoint that `train` produces with the default seeds,
which is bit-identical across retrains on the same stack.

Runtime: about 1 h 20 min on an idle RTX 5090 (training takes under a minute); peak GPU memory under 8 GB.

### MDLM-OWT: order disagreement (§3.3, Fig. 2; App. D) and text infilling (§5.4, Table 4)

The pretrained 170M masked diffusion LM of Sahoo et al. (2024), used without training.

**Pinned assets** (downloaded on first use into the Hugging Face cache)

| asset | id | revision |
|---|---|---|
| model weights and config | `kuleshov-group/mdlm-owt` (`config.json`, `model.safetensors`) | `d0958fa851335ece6c15260ce0025f030673c0fb` |
| tokenizer (GPT-2 BPE, fast) | `openai-community/gpt2` | `607a30d783dfa663caf39e06633721c8d4cfcd7e` |
| prompts and passages | `Salesforce/wikitext`, file `wikitext-103-raw-v1/validation-00000-of-00001.parquet` | `b08601e04326c79dfdd32d625aee71d232d685c3` |

We do not run the checkpoint's own `modeling_mdlm.py` (that would need `trust_remote_code`, and it imports
`flash_attn`). Only `config.json` and `model.safetensors` are downloaded.
- `oms/mdlm.py` reimplements the inference forward pass, using SDPA instead of flash attention and
  keeping the released dtypes and bf16 autocast regions. On an RTX 5090 its logits are bitwise
  identical to those of the SDPA-patched copy of the released code that produced the paper's runs.
- The regenerated argmaxes are bitwise identical to the paper's artifacts, as is every statistic they store.
- The b192 rank correlations reproduce bitwise only with `--batch_size 8`, the scoring chunk of the
  paper's b192 run. The default of 16 is the chunk of its b96 run and moves the b192 mean ρ by 2e-4.

**Prompts and passages.**
- Fig. 2 prompts are the first 8 GPT-2 tokens of 30 WikiText-103 validation lines with more than 64
  words, chosen by a `RandomState(7)` shuffle. Each sequence has T = 64 positions, of which 56 are filled.
- Infilling passages are the first 52 tokens of 300 lines with more than 104 words, chosen by a
  `RandomState(17)` shuffle. Tokens 24–27 are masked.
- Beam-search infilling costs 1 + 3B forward passes.

**Commands** (in order; `bash scripts/mdlm_owt.sh` runs them all, plus `--overwrite` to replace results)

    python -m experiments.mdlm_owt phenomenon --beam_width 96    # §3.3, Fig. 2
    python -m experiments.mdlm_owt phenomenon --beam_width 192   # App. D, beam-width table
    python -m experiments.mdlm_owt rescore                       # both widths on a common pool
    python -m experiments.mdlm_owt epsilon                       # ε / Δ / M (not in the paper)
    python -m experiments.mdlm_owt infill                        # §5.4, Table 4; true-span order test
    python -m experiments.mdlm_owt report                        # tables.md and the figure

**Outputs.** One JSON per run in `results/mdlm_owt/`, named by its parameters. Each JSON holds the
per-prompt or per-passage data behind every statistic: argmaxes, beam scores, score matrices,
per-order log-probs and per-arm metrics. `results/mdlm_owt/tables.md` gives every MDLM-OWT number
with its source file, and `results/figures/mdlm_owt_phenomenon.png` is Fig. 2.

Runtime: about 35 min on an idle RTX 5090, after the Hugging Face downloads; peak GPU memory under 8 GB.

### Megascale: zero-shot protein stability with ProteinMPNN (§5.3, Table 3)

    bash scripts/megascale.sh      # assets -> prepare -> score -> report; resumable; add --overwrite to replace existing outputs

| Asset | Source | Pin |
|---|---|---|
| Megascale data | Tsuboyama et al. 2023, Zenodo [7992926](https://zenodo.org/records/7992926) (v2_230420, CC BY 4.0): `Processed_K50_dG_datasets.zip` → `Tsuboyama2023_Dataset2_Dataset3_20230416.csv` | zip md5 `f7e8c553efee734cf161ee6f2b0a09cf`; CSV sha256 `0c7b2bf1f162122d83d5bb39b901cc446e436b5643684ca268f934be145d8398` |
| Backbones | same record: `AlphaFold_model_PDBs.zip` (862 AlphaFold models, 337 used) | zip md5 `c29317a75f28d008b2718316995902ef` |
| StaB-ddG | https://github.com/LDeng0205/StaB-ddG (MIT), commit `8a8109648448ea0994a219d1d9fd8a59ebfc82a7` | |
| ProteinMPNN weights | `v_48_020` soluble weights ([dauparas/ProteinMPNN](https://github.com/dauparas/ProteinMPNN) `soluble_model_weights/v_48_020.pt`, MIT), shipped by StaB-ddG as `model_ckpts/proteinmpnn.pt` | sha256 `7af52d090172c230c7f0e9d21e02203f6b3a38b16db58d3c7a3960e0a9a6e31a`; 1,660,485 parameters |

The script puts the assets under `data/`: about 1 GB of zips, 0.7 GB unpacked (about 11 min to download on our connection).
Override the locations with `MEGASCALE_DIR` and `STABDDG_DIR`. StaB-ddG is
imported by putting `STABDDG_DIR` on `sys.path` (no `pip install`).

**StaB-ddG use.** We use only StaB-ddG's copy of ProteinMPNN (`stabddg/mpnn_utils.py`: `ProteinMPNN`
with `fix_order`, `parse_PDB`, `featurize`) and the weights it ships. We do not use its data processing,
its fine-tuned checkpoints or its `StaBddG` wrapper. Its `mega_splits.pkl` is read only to report overlap.

**Wild types.**
- Start from the WT names that have an AlphaFold model: 401 of 479.
- Keep single substitutions: `mut_type` matches `^[A-Z]\d+[A-Z]$`, `ddG_ML` is numeric, and the
  sequence has the backbone's length.
- Keep WTs with at least 10 such mutants.

This gives 337 WTs (181 natural, 146 designed, 10 variant backgrounds) and 306,501 mutants.
StaB-ddG's 298 train/val/test WTs are a strict subset of these 337; unlike us, StaB-ddG also keeps
multi-mutants. The list is in `results/megascale/wild_types.json`.

**Score.** log p_σ(mutant | backbone), from one teacher-forced ProteinMPNN forward pass, with zero
backbone noise and no WT term subtracted. Estimators:
- random σ per mutant;
- per-mutant OMS: M fresh orders per mutant (not reported in the paper);
- shared OMS: the first M of 32 orders shared by every mutant of a WT (the orders depend only on the
  WT's length);
- fixed L2R;
- a fixed confidence order: positions sorted by max log-prob from one L2R pass on the WT;
- each of the 32 shared orders on its own.

**Metrics.** Per-WT Spearman ρ against `ddG_ML` (> 0 means stabilizing), and enrichment@k:
(mean ddG of the top-k by score − mean ddG) / (mean ddG of the true top-k − mean ddG).
Uncertainty is a 10,000-sample WT bootstrap. Cluster CIs resample groups of equal-length WTs.

**Relation to StaB-ddG.** Each StaB-ddG `folding_ddG` call at inference draws one decoding order and
0.1 Å of backbone noise. It applies both to the WT and to every mutant in the batch, and predicts
ddG = log p_σ(mut) − log p_σ(WT); `run_stabddg.py` averages 20 such draws. Its
`use_antithetic_variates` flag means one draw shared across the batch (common random numbers), not
antithetic σ/σ^R pairs.

Our shared OMS is therefore the same shared-order average, with two differences: no backbone noise, and
orders shared across all mutants of a WT rather than per batch. Because the orders are shared, the WT
term is a constant and drops out of the ranking. Per-mutant OMS has no StaB-ddG counterpart.

**Seeds.** `--seed 0` sets the random σ for WT i to seed + 100·i and the per-mutant orders to
seed + 100·i + 1000 + k. The shared orders come from `--shared_seed 20260726` and depend only on L, so
WTs of equal length share them; that is why the report also gives cluster CIs.

**Cost.** 55 row-forwards per mutant (1 random + 20 per-mutant + 32 shared + L2R + confidence order),
about 16.9M in total, plus one WT pass per WT. Peak GPU memory is about 6 GB at
`--tokens_per_batch 10000`. Runtime: about 1 h 40 min on an idle RTX 5090, after the asset download.

**Outputs.**
- `results/megascale/wild_types.json`: the WT list and input checksums.
- `results/megascale/per_wt_metrics.json`: per-WT metrics for every estimator and every shared order.
- `results/megascale/report.json` and `tables.md`: every number in the paper.
- `results/megascale/cache/` (gitignored, 56 MB): raw per-order float32 scores per WT. The scoring
  step resumes from this cache.

## License

MIT (see `LICENSE`). `oms/mdlm.py` contains an inference-only port of the MDLM model code
([kuleshov-group/mdlm](https://github.com/kuleshov-group/mdlm), Apache-2.0). The external assets keep their own
licenses: MDLM-OWT weights Apache-2.0, ProteinMPNN and StaB-ddG MIT, Megascale CC BY 4.0.

## Citation

    @inproceedings{deng2026oms,
      title     = {Order-Marginalized Scoring for Any-Order Autoregressive Models},
      author    = {Deng, Arthur and Thrun, Sebastian},
      booktitle = {Advances in Neural Information Processing Systems},
      year      = {2026}
    }
