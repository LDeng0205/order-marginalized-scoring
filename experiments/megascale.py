"""Megascale zero-shot protein stability (paper §5.3, Table 3, App. E "Megascale data and ProteinMPNN").

    prepare  the 337-WT filter -> results/megascale/wild_types.json
             (WT list with seed index, length, natural/designed/variant, StaB-ddG split membership)
    score    every mutant under every arm (oms.megascale.score_wild_type) -> per-WT metrics in
             results/megascale/<name>.json; raw per-order float32 scores, one .npz per WT, in
             results/megascale/cache/<name>/ (gitignored; also the resume point)
    report   Table 3 and the §5.3 numbers, the estimators not in the paper, and paired contrasts
             -> results/megascale/report.json and results/megascale/tables.md

Run from the repo root, e.g. `python -m experiments.megascale score`; scripts/megascale.sh has the
exact sequence.
"""
from __future__ import annotations

import argparse
import logging
import os
import pickle
import time
from pathlib import Path

import numpy as np

from oms import megascale as ms
from oms.stats import bootstrap_ci, bootstrap_median_se, bootstrap_se
from oms.utils import DEVICE, RESULTS_DIR, file_sha256, load_result, save_result, setup

log = logging.getLogger("megascale")
OUT_DIR = RESULTS_DIR / "megascale"
WILD_TYPES = "wild_types.json"


# --------------------------------------------------------------------------- prepare

def prepare(args) -> None:
    df = ms.load_dataset(args.csv)
    available = set(os.listdir(args.pdb_dir))
    lengths = {w: len(ms.parse_backbone(args.pdb_dir / ms.pdb_file(w))["seq"])
               for w in df["WT_name"].unique() if ms.pdb_file(w) in available}
    wts = ms.select_wild_types(df, lengths)
    with open(ms.STABDDG_DIR / "data" / "rocklin" / "mega_splits.pkl", "rb") as f:   # StaB-ddG's 298 WTs
        splits = pickle.load(f)
    stabddg = {str(w) for part in ("train", "val", "test") for w in splits[part]}
    names = [w.name for w in wts]
    kinds = [w.kind for w in wts]
    result = {
        "wild_types": [{**vars(w), "in_stabddg_splits": w.name in stabddg} for w in wts],
        "counts": {"wt_names_in_csv": int(df["WT_name"].nunique()), "with_alphafold_model": len(lengths),
                   "selected": len(wts), "mutants": sum(w.n_mutants for w in wts),
                   **{k: kinds.count(k) for k in ("natural", "designed", "variant")},
                   "stabddg_splits": len(stabddg), "stabddg_splits_selected": len(stabddg & set(names)),
                   "distinct_lengths": len({w.length for w in wts})},
        "inputs": input_checksums(args, names, weights=False),
    }
    save_result(args.out_dir / WILD_TYPES, result, config={"min_mutants": ms.MIN_MUTANTS}, overwrite=args.overwrite)
    log.info("counts: %s", result["counts"])


def input_checksums(args, wt_names, weights=True) -> dict:
    out = {"csv_sha256": file_sha256(args.csv), "pdb_digest": ms.pdb_digest(args.pdb_dir, wt_names)}
    if weights:
        out["weights_sha256"] = file_sha256(args.weights)
    return out


# --------------------------------------------------------------------------- score

def score(args) -> None:
    out = args.out_dir / f"{args.name}.json"
    if out.exists() and not args.overwrite:  # fail before scoring, not after
        raise FileExistsError(f"{out} exists; pass --overwrite to replace it")
    prepared = load_result(args.out_dir / WILD_TYPES)["result"]
    wts = [ms.WildType(**{k: w[k] for k in ("name", "seed_index", "length", "n_mutants", "kind")})
           for w in prepared["wild_types"]]
    if args.wts:
        unknown = set(args.wts) - {w.name for w in wts}
        assert not unknown, f"not in {WILD_TYPES}: {sorted(unknown)}"
        wts = [w for w in wts if w.name in args.wts]
    config = {"seed": args.seed, "shared_seed": args.shared_seed, "per_mutant_M": args.per_mutant_M,
              "shared_M": args.shared_M, "n_per_mutant": max(args.per_mutant_M), "n_shared": max(args.shared_M),
              "tokens_per_batch": args.tokens_per_batch, "wild_types": [w.name for w in wts],
              "inputs": input_checksums(args, [w.name for w in wts])}
    assert config["inputs"]["csv_sha256"] == prepared["inputs"]["csv_sha256"], f"{args.csv} is not the CSV prepare used"
    cache_config = {k: config[k] for k in ("seed", "shared_seed", "n_per_mutant", "n_shared", "tokens_per_batch")}
    cache_dir = args.out_dir / "cache" / args.name
    groups = dict(tuple(ms.load_dataset(args.csv).groupby("WT_name")))
    model = ms.load_proteinmpnn(args.weights, DEVICE)

    per_wt, t0 = {}, time.time()
    for i, wt in enumerate(wts):
        path = cache_dir / (wt.name.replace("|", "_") + ".npz")
        if path.exists() and not args.overwrite:
            raw, ddg, cached = ms.load_wt_cache(path)
            assert cached == {**cache_config, "wt": wt.name}, f"{path} was made with {cached}; pass --overwrite"
        else:
            mutants = ms.single_mutants(groups[wt.name], wt.length)
            assert len(mutants) == wt.n_mutants
            ddg = mutants["ddG_ML"].to_numpy(np.float64)
            bb = ms.load_backbone(args.pdb_dir / ms.pdb_file(wt.name), DEVICE)
            raw = ms.score_wild_type(model, bb, ms.encode(mutants["aa_seq"].tolist()), wt.seed_index,
                                     seed=args.seed, shared_seed=args.shared_seed,
                                     n_per_mutant=config["n_per_mutant"], n_shared=config["n_shared"],
                                     tokens_per_batch=args.tokens_per_batch)
            ms.save_wt_cache(path, raw, ddg, {**cache_config, "wt": wt.name})
        per_wt[wt.name] = ms.summarize_wild_type(raw, ddg, args.per_mutant_M, args.shared_M)
        log.info("[%d/%d] %s L=%d N=%d  random %.3f | per-mutant M%d %.3f | shared M%d %.3f",
                 i + 1, len(wts), wt.name, wt.length, len(ddg), per_wt[wt.name]["random_sigma"]["rho"],
                 max(args.per_mutant_M), per_wt[wt.name][f"per_mutant_M{max(args.per_mutant_M)}"]["rho"],
                 max(args.shared_M), per_wt[wt.name][f"shared_M{max(args.shared_M)}"]["rho"])
    save_result(out, {"per_wt": per_wt}, config,
                timing={"seconds": time.time() - t0}, overwrite=args.overwrite)


# --------------------------------------------------------------------------- report

def per_wt_arrays(scores: dict) -> dict[str, dict[str, np.ndarray]]:
    """{row: {metric: (n_wt,)}}, adding "fixed_shared_mean" = per-WT mean over the shared orders."""
    per_wt = scores["result"]["per_wt"]
    names = scores["config"]["wild_types"]
    rows = {e: {m: np.array([per_wt[w][e][m] for w in names]) for m in per_wt[names[0]][e]}
            for e in per_wt[names[0]] if e != "fixed_shared"}
    rows["fixed_shared_mean"] = {m: np.array([np.mean(per_wt[w]["fixed_shared"][m]) for w in names])
                                 for m in per_wt[names[0]]["fixed_shared"]}
    return rows


def paired(a: np.ndarray, b: np.ndarray, lengths: np.ndarray, n_boot: int, seed: int) -> dict:
    """Paired per-WT difference a - b: mean, SE, 95% WT-bootstrap CI, 95% cluster CI (clusters = WT length)."""
    d = a - b
    return {"mean": float(d.mean()), "se": bootstrap_se(d, n_boot, seed), "ci": bootstrap_ci(d, n_boot, seed),
            "cluster_ci": bootstrap_ci(d, n_boot, seed, clusters=lengths), "n_better": int((d > 0).sum()),
            "n": len(d)}


TABLE_ROWS = [  # (row key, label, cost in row-forwards per mutant)
    ("random_sigma", "Random σ per mutant", "1"),
    ("per_mutant_M8", "Per-mutant OMS M=8", "8"),
    ("per_mutant_M20", "Per-mutant OMS M=20", "20"),
    ("l2r", "Fixed L2R", "1"),
    ("top_prob", "Fixed top-prob (computed on WT; see note)", "1 (+1 WT pass)"),
    ("fixed_shared_mean", "Fixed shared random order (mean of 32)", "1"),
    ("shared_M4", "Shared OMS M=4", "4"),
    ("shared_M8", "Shared OMS M=8", "8"),
    ("shared_M16", "Shared OMS M=16", "16"),
    ("shared_M32", "Shared OMS M=32", "32"),
]
CONTRASTS = [  # (a, b, where the number is used)
    ("per_mutant_M8", "random_sigma", "per-mutant OMS M=8 vs a fresh random order per mutant"),
    ("shared_M20", "per_mutant_M20", "shared vs per-mutant orders at equal M=20"),
    ("shared_M8", "per_mutant_M8", "shared vs per-mutant orders at equal M=8"),
    ("shared_M32", "shared_M8", "shared OMS M=32 minus M=8"),
    ("shared_M32", "l2r", "shared OMS M=32 vs fixed L2R"),
    ("shared_M32", "top_prob", "shared OMS M=32 vs fixed top-prob"),
    ("fixed_shared_mean", "random_sigma", "any fixed shared order vs a fresh order per mutant"),
    ("shared_M32", "random_sigma", "shared OMS M=32 vs the paper's baseline"),
]


def report(args) -> None:
    scores_path = args.out_dir / f"{args.name}.json"
    scores, wt_info = load_result(scores_path), load_result(args.out_dir / WILD_TYPES)["result"]
    info = {w["name"]: w for w in wt_info["wild_types"]}
    names = scores["config"]["wild_types"]
    lengths = np.array([info[w]["length"] for w in names])
    rows = per_wt_arrays(scores)
    nb, bs = args.n_boot, args.boot_seed
    ref = rows["fixed_shared_mean"]
    table = {}
    for key, *_ in TABLE_ROWS:
        r = rows[key]
        table[key] = {"rho_mean": float(r["rho"].mean()), "rho_mean_se": bootstrap_se(r["rho"], nb, bs),
                      "rho_median": float(np.median(r["rho"])), "rho_median_se": bootstrap_median_se(r["rho"], nb, bs),
                      **{f"{m}_mean": float(r[m].mean()) for m in r if m != "rho"},
                      **{f"{m}_se": bootstrap_se(r[m], nb, bs) for m in r if m != "rho"},
                      "delta_vs_fixed_shared_mean": {m: paired(r[m], ref[m], lengths, nb, bs) for m in r}}
    contrasts = {f"{a} - {b}": {"use": use, **paired(rows[a]["rho"], rows[b]["rho"], lengths, nb, bs)}
                 for a, b, use in CONTRASTS}
    fixed_index_means = [float(np.mean([scores["result"]["per_wt"][w]["fixed_shared"]["rho"][f] for w in names]))
                         for f in range(scores["config"]["n_shared"])]
    result = {"n_wt": len(names), "n_mutants": int(sum(info[w]["n_mutants"] for w in names)),
              "data": wt_info["counts"], "model": {"n_parameters": ms.n_parameters(args.weights),
                                                   "weights_sha256": file_sha256(args.weights)},
              "table": table, "contrasts": contrasts,
              "fixed_shared_order_mean_rho_range": [min(fixed_index_means), max(fixed_index_means)]}
    config = {"scores": scores_path.name, "n_boot": nb, "boot_seed": bs, "clusters": "WT length"}
    save_result(args.out_dir / "report.json", result, config, overwrite=args.overwrite)
    (args.out_dir / "tables.md").write_text(tables_md(result, scores_path.name, scores["config"], nb))
    log.info("wrote %s", args.out_dir / "tables.md")


def tables_md(r: dict, scores_name: str, cfg: dict, n_boot: int) -> str:
    t, c, d = r["table"], r["contrasts"], r["data"]
    pm = lambda x, se, p=3: f"{x:+.{p}f} ± {se:.{p}f}"                              # noqa: E731
    ci = lambda lo_hi: f"[{lo_hi[0]:+.4f}, {lo_hi[1]:+.4f}]"                        # noqa: E731
    src = f"`results/megascale/report.json` (from `{scores_name}`, `wild_types.json`)"
    g = c["per_mutant_M8 - random_sigma"]
    lines = ["# Megascale tables (generated by `python -m experiments.megascale report`)", "",
             f"Every number below is in {src}. n = {r['n_wt']} wild types, {r['n_mutants']:,} single "
             f"mutants. ± is the WT-bootstrap SE and [..] a 95% percentile CI ({n_boot:,} resamples); "
             "\"cluster\" CIs resample whole groups of equal-length WTs, which share their random orders."]
    lines += ["", "## Data (App. \"Megascale data\"; `wild_types.json`)", "",
              f"- WT names in the CSV: {d['wt_names_in_csv']}; with an AlphaFold model: {d['with_alphafold_model']}; "
              f"selected (≥{ms.MIN_MUTANTS} single substitutions with ddG_ML): **{d['selected']}**, "
              f"{d['mutants']:,} mutants, {d['distinct_lengths']} distinct lengths.",
              f"- {d['natural']} natural, {d['designed']} designed, {d['variant']} variant backgrounds "
              f"({d['designed'] + d['variant']} designed or variant).",
              f"- StaB-ddG's Megascale splits (train + val + test) have {d['stabddg_splits']} WTs; "
              f"{d['stabddg_splits_selected']} of them are in this set.",
              f"- ProteinMPNN v_48_020 (soluble): {r['model']['n_parameters']:,} parameters "
              f"(weights sha256 {r['model']['weights_sha256'][:12]}…).", "",
              "## Per-mutant OMS, M=8 (not in the paper)", "",
              "| Method | mean ρ | median ρ |", "|---|---|---|"]
    for key, label in (("random_sigma", "Single random σ per mutant (baseline)"),
                       ("per_mutant_M8", "μ̂_{M=8} per mutant (OMS)")):
        lines.append(f"| {label} | {pm(t[key]['rho_mean'], t[key]['rho_mean_se'])} | "
                     f"{pm(t[key]['rho_median'], t[key]['rho_median_se'])} |")
    lines += ["", f"Paired gain ρ(M=8 per mutant) − ρ(baseline) = {g['mean']:+.3f} ± {g['se']:.3f}, "
              f"95% CI {ci(g['ci'])}; better on {g['n_better']}/{g['n']} WTs.", "",
              "## Table 3, with additional estimators", "",
              "Cost = ProteinMPNN row-forwards per mutant (one forward scores a whole sequence under one order). "
              "Δ = paired per-WT difference vs the fixed-shared-order mean; n↑ = WTs where Δ > 0.", "",
              "| Method | Cost | mean ρ | median ρ | enrich@5 | enrich@10 | enrich@20 | Δρ vs fixed mean [95% CI] | cluster CI | n↑ |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for key, label, cost in TABLE_ROWS:
        x = t[key]
        dlt = x["delta_vs_fixed_shared_mean"]["rho"]
        delta = ("0 (reference)", "—", "—") if key == "fixed_shared_mean" else \
            (f"{dlt['mean']:+.4f} {ci(dlt['ci'])}", ci(dlt["cluster_ci"]), f"{dlt['n_better']}/{dlt['n']}")
        enr = " | ".join(f"{x[f'enrich@{k}_mean']:.3f} ± {x[f'enrich@{k}_se']:.3f}" for k in ms.ENRICHMENT_KS)
        lines.append(f"| {label} | {cost} | {pm(x['rho_mean'], x['rho_mean_se'])} | "
                     f"{pm(x['rho_median'], x['rho_median_se'])} | {enr} | {delta[0]} | {delta[1]} | {delta[2]} |")
    lines += ["", "Enrichment Δ vs the fixed-shared-order mean (paired, 95% CI):", "",
              "| Method | Δ enrich@5 | Δ enrich@10 | Δ enrich@20 |", "|---|---|---|---|"]
    for key, label, _ in TABLE_ROWS:
        if key != "fixed_shared_mean":
            dl = t[key]["delta_vs_fixed_shared_mean"]
            lines.append(f"| {label} | " + " | ".join(
                f"{dl[f'enrich@{k}']['mean']:+.4f} {ci(dl[f'enrich@{k}']['ci'])}" for k in ms.ENRICHMENT_KS) + " |")
    lo, hi = r["fixed_shared_order_mean_rho_range"]
    lines += ["", f"Mean ρ of each of the {cfg['n_shared']} shared orders on its own ranges over [{lo:+.4f}, {hi:+.4f}].",
              "", "## Contrasts (paired per-WT Δρ)", "",
              "| Contrast | Use | Δρ ± SE | 95% CI | cluster CI | n↑ |", "|---|---|---|---|---|---|"]
    for name, x in c.items():
        lines.append(f"| {name} | {x['use']} | {x['mean']:+.4f} ± {x['se']:.4f} | {ci(x['ci'])} | "
                     f"{ci(x['cluster_ci'])} | {x['n_better']}/{x['n']} |")
    lines += ["", "## Notes", "",
              "- Shared OMS M uses the first M of the 32 shared orders; per-mutant OMS M=8 uses the first 8 of "
              "the 20 per-mutant orders.",
              "- \"Top-prob\" is a fixed confidence order: positions sorted by decreasing max log-prob from one "
              "L2R pass on the WT (`oms.megascale.confidence_order`). It is not adaptive.",
              "- Scores are log p_σ(mutant | backbone) with no wild-type term; under shared orders this ranks "
              "mutants exactly like StaB-ddG's ddG with the same orders.", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- CLI

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", type=Path, default=OUT_DIR)
    p.add_argument("--seed", type=int, default=0,
                   help="global seed; base of the per-mutant order seeds (seed + 100 * seed_index [+ 1000 + k])")
    p.add_argument("--overwrite", action="store_true", help="replace existing results (and, for score, cached WTs)")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("prepare", "score"):
        s = sub.add_parser(name)
        s.add_argument("--csv", type=Path, default=ms.CSV_PATH)
        s.add_argument("--pdb_dir", type=Path, default=ms.PDB_DIR)
        if name == "score":
            s.add_argument("--weights", type=Path, default=ms.WEIGHTS_PATH)
            s.add_argument("--name", default="per_wt_metrics", help="result file stem and cache subdirectory")
            s.add_argument("--wts", nargs="+", help="score only these WT names (default: all in wild_types.json)")
            s.add_argument("--shared_seed", type=int, default=20260726, help="seed of the orders shared within a WT")
            s.add_argument("--per_mutant_M", type=int, nargs="+", default=[8, 20])
            s.add_argument("--shared_M", type=int, nargs="+", default=[4, 8, 16, 20, 32])
            s.add_argument("--tokens_per_batch", type=int, default=10_000)
    r = sub.add_parser("report")
    r.add_argument("--name", default="per_wt_metrics", help="score result to report on")
    r.add_argument("--weights", type=Path, default=ms.WEIGHTS_PATH, help="only for the parameter count")
    r.add_argument("--n_boot", type=int, default=10_000)
    r.add_argument("--boot_seed", type=int, default=42)
    args = p.parse_args()
    setup(args.seed)
    {"prepare": prepare, "score": score, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
