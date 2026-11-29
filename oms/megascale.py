"""Megascale zero-shot protein stability with ProteinMPNN (paper §5.3, Table 3, App. E "Megascale data and ProteinMPNN").

    load_dataset, select_wild_types   Tsuboyama et al. (2023) data and the 337-WT filter
    load_proteinmpnn, n_parameters    ProteinMPNN v_48_020 (soluble), App. "~1.7M parameters"
    load_backbone                     a featurised AlphaFold backbone
    log_p_sigma                       log p_sigma(seq | X) of each row under its own decoding order
    seeded_orders, confidence_order   the decoding orders of every scoring arm
    score_wild_type                   per-order scores of every arm for the mutants of one WT
    estimators                        per-mutant estimator scores from the per-order scores
    wt_metrics                        per-WT Spearman rho and enrichment@k

Score. For a full amino-acid sequence s of length L and an order sigma,

    log p_sigma(s | X) = sum_t log p(s_sigma(t) | X, s_sigma(<t)),

which ProteinMPNN returns in ONE teacher-forced forward pass: the decoder's causal mask is built
from sigma (StaB-ddG's `fix_order` argument). A mutant's score is log p_sigma(mutant | X) itself;
no wild-type term is subtracted. Under orders shared by all mutants of a WT this ranks mutants
exactly like StaB-ddG's ddG = log p_sigma(mutant) - log p_sigma(WT). Backbone noise is zero.

Estimators (each gives one score per mutant; rho is then computed within each WT):

    random_sigma      one fresh order per mutant                      Table 3, random sigma per mutant
    per_mutant_M{M}   mean over M fresh orders per mutant             not in the paper
    shared_M{M}       mean over the first M of the shared orders      Table 3, shared OMS
    fixed_shared[f]   shared order f alone                            Table 3, fixed shared random order
    l2r               identity order                                  Table 3, fixed L2R
    top_prob          confidence order from one L2R pass on the WT    (see `confidence_order`)

Randomness. Every random order is argsort(|N(0,1)|) drawn from a CPU generator with an explicit
seed. The defaults seed=0, shared_seed=20260726 reproduce the paper:

    random_sigma      seed + 100 * seed_index
    per_mutant, k<M   seed + 100 * seed_index + 1000 + k
    shared orders     shared_seed: they depend only on L, so WTs of equal length share them
                      (report clusters WTs by length for this). The first M of the n_shared
                      orders give shared_M{M}.

seed_index is a WT's rank among the 401 WT names that have an AlphaFold model. A quirk kept for
exact reproduction: per-mutant order k=0 of WT i uses the random_sigma seed of WT i+10.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from .utils import DATA_DIR, file_sha256

MEGASCALE_DIR = DATA_DIR / "megascale"
CSV_PATH = MEGASCALE_DIR / "Tsuboyama2023_Dataset2_Dataset3_20230416.csv"
PDB_DIR = MEGASCALE_DIR / "AlphaFold_model_PDBs"
STABDDG_DIR = Path(os.environ.get("STABDDG_DIR", DATA_DIR / "StaB-ddG"))
WEIGHTS_PATH = STABDDG_DIR / "model_ckpts" / "proteinmpnn.pt"   # = ProteinMPNN soluble_model_weights/v_48_020.pt

ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"          # ProteinMPNN's 21 tokens, X = unknown
SINGLE_SUBSTITUTION = r"^[A-Z]\d+[A-Z]$"    # mut_type of a single-residue substitution, e.g. "A12G"
MIN_MUTANTS = 10
ENRICHMENT_KS = (5, 10, 20)
PER_MUTANT_SEED_OFFSET = 1000
SEED_STRIDE = 100                           # per-WT seed spacing; caps per-mutant M at 100


def _mpnn_utils():
    """StaB-ddG's copy of ProteinMPNN (`stabddg/mpnn_utils.py`), which adds `fix_order`."""
    if str(STABDDG_DIR) not in sys.path:
        sys.path.insert(0, str(STABDDG_DIR))
    from stabddg import mpnn_utils
    return mpnn_utils


def pdb_digest(pdb_dir: Path, wt_names: list[str]) -> str:
    """sha256 over (file name, file sha256) of the backbones of `wt_names`."""
    h = hashlib.sha256()
    for name in sorted(wt_names):
        h.update(f"{pdb_file(name)} {file_sha256(pdb_dir / pdb_file(name))}\n".encode())
    return h.hexdigest()


# --------------------------------------------------------------------------- data and WT filter

@dataclass(frozen=True)
class WildType:
    name: str        # WT_name in the CSV, e.g. "1A32.pdb"
    seed_index: int  # rank among WT names that have an AlphaFold model; sets the per-mutant seeds
    length: int      # backbone length L
    n_mutants: int
    kind: str        # natural | designed | variant


def pdb_file(wt_name: str) -> str:
    """AlphaFold model file of a WT: '|' in WT_name is ':' in the Zenodo file name."""
    return wt_name.replace("|", ":")


def wt_kind(wt_name: str) -> str:
    """natural = a PDB-ID domain; variant = a mutated background of one ("v2_2LC2.pdb"); else designed."""
    base = wt_name.removesuffix(".pdb")
    if re.fullmatch(r"\d[A-Z0-9]{3}", base):
        return "natural"
    if re.fullmatch(r"v\d.*_\d[A-Z0-9]{3}", base):
        return "variant"
    return "designed"


def load_dataset(csv_path=CSV_PATH) -> pd.DataFrame:
    df = pd.read_csv(csv_path, usecols=["WT_name", "mut_type", "aa_seq", "ddG_ML"])
    df["ddG_ML"] = pd.to_numeric(df["ddG_ML"], errors="coerce")   # "-" (no ML estimate) -> NaN
    return df


def single_mutants(group: pd.DataFrame, length: int) -> pd.DataFrame:
    """Rows of one WT that are single substitutions with a ddG_ML and a sequence of the backbone's length."""
    rows = group[group["mut_type"].str.match(SINGLE_SUBSTITUTION, na=False)].dropna(subset=["ddG_ML", "aa_seq"])
    return rows[rows["aa_seq"].str.len() == length]


def select_wild_types(df: pd.DataFrame, pdb_lengths: dict[str, int],
                      min_mutants: int = MIN_MUTANTS) -> list[WildType]:
    """The 337-WT filter: WT names with an AlphaFold model (`pdb_lengths`: name -> L), in sorted order,
    that have >= min_mutants single substitutions passing `single_mutants`."""
    groups = [(w, g) for w, g in df.groupby("WT_name") if w in pdb_lengths]   # groupby sorts by name
    out = []
    for seed_index, (name, group) in enumerate(groups):
        n = len(single_mutants(group, pdb_lengths[name]))
        if n >= min_mutants:
            out.append(WildType(name, seed_index, pdb_lengths[name], n, wt_kind(name)))
    return out


def encode(seqs: list[str]) -> torch.LongTensor:
    """Amino-acid strings of equal length L -> (N, L) ProteinMPNN token ids (unknown letters -> X)."""
    idx = {a: i for i, a in enumerate(ALPHABET)}
    return torch.tensor([[idx.get(a, idx["X"]) for a in s] for s in seqs], dtype=torch.long)


# --------------------------------------------------------------------------- model and backbone

def load_proteinmpnn(weights=WEIGHTS_PATH, device="cpu"):
    """ProteinMPNN with the v_48_020 architecture (k=48, hidden 128, 3+3 layers), no noise, no dropout."""
    model = _mpnn_utils().ProteinMPNN(num_letters=21, node_features=128, edge_features=128, hidden_dim=128,
                                      num_encoder_layers=3, num_decoder_layers=3, k_neighbors=48,
                                      augment_eps=0.0, dropout=0.0)
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True)["model_state_dict"])
    return model.to(device).eval()


def n_parameters(weights=WEIGHTS_PATH) -> int:
    return sum(v.numel() for v in torch.load(weights, map_location="cpu", weights_only=True)["model_state_dict"].values())


@dataclass
class Backbone:
    """StaB-ddG `featurize` output for one structure (batch 1), every chain decoded."""
    X: torch.Tensor               # (1, L, 4, 3) N, CA, C, O coordinates
    wt_seq: torch.Tensor          # (1, L) sequence in the model file
    mask: torch.Tensor            # (1, L) 1 where all backbone atoms are present
    chain_M: torch.Tensor         # (1, L) 1 = decoded position
    residue_idx: torch.Tensor     # (1, L)
    chain_encoding: torch.Tensor  # (1, L)

    @property
    def length(self) -> int:
        return self.X.shape[1]


def parse_backbone(pdb_path) -> dict:
    """StaB-ddG `parse_PDB` dict of one structure, with every chain marked for decoding."""
    domain = _mpnn_utils().parse_PDB(str(pdb_path))[0]
    domain["masked_list"] = [k.removeprefix("seq_chain_") for k in domain if k.startswith("seq_chain_")]
    domain["visible_list"] = []
    return domain


def load_backbone(pdb_path, device) -> Backbone:
    X, S, mask, _, chain_M, residue_idx, _, chain_encoding = _mpnn_utils().featurize([parse_backbone(pdb_path)], device)
    return Backbone(X, S, mask, chain_M, residue_idx, chain_encoding)


def _forward(model, bb: Backbone, seqs: torch.LongTensor, orders: torch.LongTensor) -> torch.Tensor:
    """ProteinMPNN log-probs (B, L, 21) of B sequences (B, L) teacher-forced under their orders (B, L)."""
    B = seqs.shape[0]
    return model(bb.X.repeat(B, 1, 1, 1), seqs, bb.mask.repeat(B, 1), bb.chain_M.repeat(B, 1),
                 bb.residue_idx.repeat(B, 1), bb.chain_encoding.repeat(B, 1),
                 fix_order=orders, fix_backbone_noise=torch.zeros_like(bb.X).repeat(B, 1, 1, 1))


@torch.no_grad()
def log_p_sigma(model, bb: Backbone, seqs: torch.LongTensor, orders: torch.LongTensor,
                tokens_per_batch: int = 10_000) -> np.ndarray:
    """log p_sigma(seq | X) of each row under its own order: seqs, orders (N, L) -> (N,) float32.

    One forward per row, batched tokens_per_batch // L rows at a time. On GPU the batch shape can
    change low-order bits, so the research batching is kept for bitwise reproduction.
    """
    N, L = seqs.shape
    assert orders.shape == (N, L) and L == bb.length
    rows = max(1, tokens_per_batch // L)
    out = np.empty(N, dtype=np.float32)
    for s in range(0, N, rows):
        S = seqs[s:s + rows].to(bb.X.device)                                       # (B, L)
        log_probs = _forward(model, bb, S, orders[s:s + rows].to(bb.X.device))     # (B, L, 21)
        out[s:s + len(S)] = (F.one_hot(S, 21) * log_probs).sum(dim=(1, 2)).cpu().numpy()
    return out


# --------------------------------------------------------------------------- orders and scoring arms

def seeded_orders(n: int, length: int, seed: int) -> torch.LongTensor:
    """n random permutations of [0, L) as an (n, L) CPU tensor: argsort of |N(0,1)| keys from a
    generator seeded with `seed` (ProteinMPNN's own random order is the same law)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.argsort(torch.abs(torch.randn(n, length, generator=g)))


@torch.no_grad()
def confidence_order(model, bb: Backbone) -> torch.LongTensor:
    """A fixed confidence ("top-prob") order (L,): positions by decreasing max_a log p(a | X, WT_<i)
    from ONE L2R teacher-forced pass on the WT; ties go to the lower position.

    It is not the adaptive top-prob order of Kim et al. (2025): revealing the most confident remaining
    position step by step through `chain_M` would return this same order, because ProteinMPNN ignores
    `chain_M` when `fix_order` is given.
    """
    identity = torch.arange(bb.length, device=bb.X.device).unsqueeze(0)          # (1, L)
    confidence = _forward(model, bb, bb.wt_seq, identity)[0].max(dim=-1).values   # (L,)
    return torch.sort(-confidence, stable=True).indices.cpu()


def score_wild_type(model, bb: Backbone, seqs: torch.LongTensor, seed_index: int, *, seed: int,
                    shared_seed: int, n_per_mutant: int, n_shared: int,
                    tokens_per_batch: int = 10_000) -> dict[str, np.ndarray]:
    """Per-order float32 scores of every arm for the mutants (N, L) of one WT:
    random_sigma (N,), per_mutant (n_per_mutant, N), shared (n_shared, N), l2r (N,), top_prob (N,).
    Cost: (3 + n_per_mutant + n_shared) * N row-forwards plus one WT forward."""
    assert n_per_mutant <= SEED_STRIDE
    N, L = seqs.shape
    base = seed + SEED_STRIDE * seed_index
    score = lambda orders: log_p_sigma(model, bb, seqs, orders, tokens_per_batch)  # noqa: E731
    every = lambda order: order.unsqueeze(0).repeat(N, 1)                           # noqa: E731  (L,) -> (N, L)
    return {
        "random_sigma": score(seeded_orders(N, L, base)),
        "per_mutant": np.stack([score(seeded_orders(N, L, base + PER_MUTANT_SEED_OFFSET + k))
                                for k in range(n_per_mutant)]),
        "shared": np.stack([score(every(tau)) for tau in seeded_orders(n_shared, L, shared_seed)]),
        "l2r": score(every(torch.arange(L))),
        "top_prob": score(every(confidence_order(model, bb))),
    }


def estimators(raw: dict[str, np.ndarray], per_mutant_M, shared_M) -> dict[str, np.ndarray]:
    """Score (N,) float64 of every estimator. Sums of <= 100 float32 log-probs are exact in float64,
    so these means do not depend on the summation order."""
    est = {k: raw[k].astype(np.float64) for k in ("random_sigma", "l2r", "top_prob")}
    for M in per_mutant_M:
        assert M <= len(raw["per_mutant"])
        est[f"per_mutant_M{M}"] = raw["per_mutant"][:M].astype(np.float64).mean(axis=0)
    for M in shared_M:
        assert M <= len(raw["shared"])
        est[f"shared_M{M}"] = raw["shared"][:M].astype(np.float64).mean(axis=0)
    return est


# --------------------------------------------------------------------------- metrics

def spearman(score: np.ndarray, ddg: np.ndarray) -> float:
    """Spearman rho of score vs ddG_ML. ddG_ML > 0 is stabilising, so rho > 0 is the right direction."""
    rho = float(spearmanr(score, ddg).statistic)
    assert np.isfinite(rho), "constant scores or labels"
    return rho


def enrichment_at_k(score: np.ndarray, ddg: np.ndarray, k: int) -> float:
    """Normalised stability of the k top-scored mutants: 0 = random pick, 1 = the k most stable.

        (mean ddG(top-k by score) - mean ddG) / (mean ddG(top-k by ddG) - mean ddG)

    Score ties are broken by mutant order in the CSV (stable sort).
    """
    assert len(ddg) >= k
    top = np.argsort(-score, kind="stable")[:k]
    best = np.sort(ddg)[::-1][:k]
    mu = ddg.mean()
    assert best.mean() > mu
    return float((ddg[top].mean() - mu) / (best.mean() - mu))


def wt_metrics(score: np.ndarray, ddg: np.ndarray, ks=ENRICHMENT_KS) -> dict[str, float]:
    return {"rho": spearman(score, ddg), **{f"enrich@{k}": enrichment_at_k(score, ddg, k) for k in ks}}


def summarize_wild_type(raw: dict[str, np.ndarray], ddg: np.ndarray, per_mutant_M, shared_M) -> dict:
    """{estimator: {metric: value}} plus "fixed_shared": {metric: [value for each shared order]}."""
    out = {name: wt_metrics(s, ddg) for name, s in estimators(raw, per_mutant_M, shared_M).items()}
    per_order = [wt_metrics(s.astype(np.float64), ddg) for s in raw["shared"]]
    out["fixed_shared"] = {m: [d[m] for d in per_order] for m in per_order[0]}
    return out


def save_wt_cache(path: Path, raw: dict[str, np.ndarray], ddg: np.ndarray, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, ddg=ddg, config=np.array(json.dumps(config, sort_keys=True)), **raw)
    tmp.replace(path)                                                               # no truncated files


def load_wt_cache(path: Path) -> tuple[dict[str, np.ndarray], np.ndarray, dict]:
    with np.load(path) as z:
        raw = {k: z[k] for k in z.files if k not in ("ddg", "config")}
        return raw, z["ddg"], json.loads(str(z["config"]))
