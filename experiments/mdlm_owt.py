"""MDLM-OWT experiments: the pretrained 170M masked diffusion LM kuleshov-group/mdlm-owt.

Subcommands (run in this order by scripts/mdlm_owt.sh; each writes results/mdlm_owt/<name>.json):

    phenomenon   §3.3, Fig. 2 and App. "beam width": K per-order beam-search argmaxes per prompt,
                 their pairwise Hamming distances and distinct counts, degenerate-mode diagnostics
                 (distinct-1), and the pairwise Spearman rho of the pool's rankings under K_score
                 fresh scoring orders. Run at --beam_width 96 (paper) and 192 (appendix).
    rescore      App. "beam width": scores the union of the b96 and b192 pools under the same
                 scoring orders, so the two widths are compared on one pool, and checks whether
                 the b192 argmax beats the b96 argmax under its own beam order (a b96 search error).
    epsilon      eps/Delta/M (not in the paper): log p_sigma of each b96 pool under n_ref orders; eps_hat
                 (a lower bound), Delta_min, Delta_top with its paired SE, Prop. 3's M, empirical M.
    infill       §5.4, Table 4, text infilling: ancestral pool + uniform pick, single-order and OMS reranking,
                 adaptive top-prob beam search, pool oracle; and the true span scored under all
                 span orders (is L2R privileged?).
    report       results/mdlm_owt/tables.md (every MDLM-OWT number, with its source file) and
                 results/figures/mdlm_owt_phenomenon.png (Fig. 2).

Every source of randomness has its own seed flag; the defaults are the values behind the paper.
"""
from __future__ import annotations

import argparse
import itertools
import logging
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from oms import mdlm
from oms.stats import bootstrap_ci, bootstrap_se, empirical_M
from oms.utils import DEVICE, RESULTS_DIR, load_result, save_result, setup

log = logging.getLogger("mdlm_owt")
OUT_DIR = RESULTS_DIR / "mdlm_owt"
FIG_PATH = RESULTS_DIR / "figures" / "mdlm_owt_phenomenon.png"


# ---------------------------------------------------------------------------------------------
# Result names: every flag that changes a result appears in its file name.
# ---------------------------------------------------------------------------------------------

def phenomenon_name(a) -> str:
    return (f"phenomenon_T{a.T}_L{a.prompt_len}_b{a.beam_width}_K{a.K_orders}_S{a.K_score}_n{a.n_prompts}"
            f"_seed{a.prompt_seed}-{a.order_seed}-{a.score_seed}.json")


def rescore_name(a) -> str:
    """rescore_<the two pools' name fields, a+b where they differ>, e.g. ..._b96+b192_..."""
    fa, fb = (Path(f).stem.removeprefix("phenomenon_").split("_") for f in a.pool_files)
    assert len(fa) == len(fb)
    return "rescore_" + "_".join(x if x == y else f"{x}+{y}" for x, y in zip(fa, fb)) + ".json"


def epsilon_name(a) -> str:
    return (f"epsilon_{Path(a.pool_file).stem.removeprefix('phenomenon_')}_ref{a.n_ref}_delta{a.delta}"
            f"_M{'-'.join(map(str, a.M_grid))}_R{a.n_resample}_seed{a.order_seed}-{a.resample_seed}.json")


def infill_name(a) -> str:
    return (f"infill_n{a.n_examples}_ctx{a.pre}-{a.suf}_span{a.span}_N{a.N}_S{a.S}"
            f"_M{'-'.join(map(str, a.Ms))}_sub{a.n_subsets}_B{'-'.join(map(str, a.beam_widths))}"
            f"_seed{a.passage_seed}-{a.sample_seed}-{a.order_seed}.json")


def default_args(subcommand: str, **overrides) -> argparse.Namespace:
    """The arguments of `subcommand` with its defaults, as if run from the command line."""
    return resolve_inputs(build_parser().parse_args([subcommand, *itertools.chain.from_iterable(
        (f"--{k}", *map(str, v if isinstance(v, list) else [v])) for k, v in overrides.items())]))


def resolve_inputs(a) -> argparse.Namespace:
    """Default inputs of rescore and epsilon: the phenomenon results of the default arguments."""
    if getattr(a, "pool_files", "") is None:
        a.pool_files = [phenomenon_name(default_args("phenomenon", beam_width=w)) for w in (96, 192)]
    if getattr(a, "pool_file", "") is None:
        a.pool_file = phenomenon_name(default_args("phenomenon"))
    return a


# ---------------------------------------------------------------------------------------------
# phenomenon
# ---------------------------------------------------------------------------------------------

def run_phenomenon(a) -> None:
    model, tok = mdlm.load_model(), mdlm.load_tokenizer()
    prompts = mdlm.wikitext_passages(tok, a.n_prompts, a.prompt_len, min_words=a.T, seed=a.prompt_seed)
    orders = mdlm.beam_orders(a.K_orders, a.prompt_len, a.T, a.order_seed)
    score_orders = mdlm.prompt_first_orders(a.K_score, a.prompt_len, a.T, a.score_seed)

    t0 = time.time()
    modes, log_w = [], []                                   # (n, K, T), (n, K)
    for i, prompt in enumerate(prompts):
        out = [mdlm.beam_search(model, prompt, sigma, a.T, a.beam_width) for sigma in orders]
        modes.append([seq for seq, _ in out])
        log_w.append([w for _, w in out])
        log.info("beam search %d/%d (%.0fs)", i + 1, len(prompts), time.time() - t0)
    t_beam = time.time() - t0

    so = torch.tensor(score_orders, device=DEVICE)
    scores = [mdlm.score_pool(model, torch.tensor(m, device=DEVICE), so, a.batch_size) for m in modes]  # (n, K, S)
    t_score = time.time() - t0 - t_beam

    per_prompt = []
    for m, S in zip(modes, scores):
        per_prompt.append({
            "n_distinct": len({tuple(s) for s in m}),
            "hamming": mdlm.pairwise_hamming(m).tolist(),
            "rho": mdlm.pairwise_spearman(S).tolist(),
            "distinct_1": [mdlm.distinct_1(s[a.prompt_len:]) for s in m],   # over the filled positions
            "single_token_fill": [len(set(s[a.prompt_len:])) == 1 for s in m],
        })
    result = {"prompts": prompts, "beam_orders": orders, "score_orders": score_orders,
              "modes": modes, "beam_log_w": log_w, "scores": [S.tolist() for S in scores],
              "per_prompt": per_prompt, "summary": phenomenon_summary(per_prompt, a.K_orders)}
    log.info("summary %s", result["summary"])
    save_result(a.results_dir / phenomenon_name(a), result, vars_config(a),
                timing={"beam_search_s": t_beam, "scoring_s": t_score}, overwrite=a.overwrite)


def phenomenon_summary(per_prompt: list[dict], K: int) -> dict:
    nd = np.array([p["n_distinct"] for p in per_prompt])
    rho = np.concatenate([p["rho"] for p in per_prompt])
    d1 = np.concatenate([p["distinct_1"] for p in per_prompt])
    return {
        "n_prompts": len(nd), "n_distinct_mean": float(nd.mean()),
        "frac_ge2_distinct": float((nd >= 2).mean()), "frac_ge5_distinct": float((nd >= 5).mean()),
        "n_prompts_all_distinct": int((nd == K).sum()),
        "hamming_mean": float(np.concatenate([p["hamming"] for p in per_prompt]).mean()),
        "rho_mean": float(rho.mean()), "rho_n_pairs": int(rho.size),
        "frac_rho_pairs_below_0.999": float((rho < 0.999).mean()),
        "distinct_1_mean": float(d1.mean()), "frac_distinct_1_below_0.2": float((d1 < 0.2).mean()),
        "frac_single_token_fill": float(np.mean([p["single_token_fill"] for p in per_prompt])),
    }


# ---------------------------------------------------------------------------------------------
# rescore
# ---------------------------------------------------------------------------------------------

def run_rescore(a) -> None:
    runs = [load_result(a.results_dir / f) for f in a.pool_files]
    widths = [r["config"]["beam_width"] for r in runs]
    A, B = (r["result"] for r in runs)
    for key in ("prompts", "beam_orders", "score_orders"):
        assert A[key] == B[key], f"pools differ in {key}; rescoring needs the same prompts and orders"
    model = mdlm.load_model()
    so = torch.tensor(A["score_orders"], device=DEVICE)

    per_prompt = []
    for i, (ma, mb) in enumerate(zip(A["modes"], B["modes"])):
        union = list(dict.fromkeys(map(tuple, ma + mb)))                          # distinct, first-seen order
        idx = {c: j for j, c in enumerate(union)}
        S = mdlm.score_pool(model, torch.tensor(union, device=DEVICE), so, a.batch_size)  # (U, K_score)
        # Each width's argmax under its own beam order sigma_k, wherever the two differ.
        diff = [k for k in range(len(ma)) if ma[k] != mb[k]]
        gain = []
        if diff:
            xs = torch.tensor([ma[k] for k in diff] + [mb[k] for k in diff], device=DEVICE)
            sig = torch.tensor([A["beam_orders"][k] for k in diff] * 2, device=DEVICE)
            lp = mdlm.log_p_order(model, xs, sig, torch.full_like(xs, mdlm.MASK_ID), a.batch_size).cpu().numpy()
            gain = (lp[len(diff):] - lp[:len(diff)]).tolist()
        per_prompt.append({"union": [list(c) for c in union], "scores": S.tolist(),
                           "pool_idx": [[idx[tuple(m)] for m in ma], [idx[tuple(m)] for m in mb]],
                           "diff_orders": diff, "own_order_gain": gain})
        log.info("rescore %d/%d |union|=%d, %d orders differ", i + 1, len(A["modes"]), len(union), len(diff))
    result = {"beam_widths": widths, "per_prompt": per_prompt, "summary": rescore_summary(per_prompt)}
    log.info("summary %s", result["summary"])
    save_result(a.results_dir / rescore_name(a), result, vars_config(a), overwrite=a.overwrite)


def rescore_summary(per_prompt: list[dict]) -> dict:
    """Mean over prompts of rho on each pool, all scored in one call under the same orders, and the
    across-prompt association of the narrow-to-wide change in rho with the change in the spread of mu~."""
    rho = {k: [] for k in ("narrow", "wide", "narrow_distinct", "wide_distinct", "union", "intersection")}
    sd_mu = {k: [] for k in ("narrow", "wide", "narrow_distinct", "wide_distinct")}
    gains = np.concatenate([p["own_order_gain"] for p in per_prompt])
    for p in per_prompt:
        S = np.asarray(p["scores"], dtype=np.float32)
        ia, ib = p["pool_idx"]
        common = sorted(set(ia) & set(ib))
        pools = {"narrow": ia, "wide": ib, "narrow_distinct": sorted(set(ia)), "wide_distinct": sorted(set(ib)),
                 "union": list(range(len(S))), "intersection": common if len(common) >= 3 else None}
        for k, rows in pools.items():
            if rows is not None:
                rho[k].append(float(mdlm.pairwise_spearman(S[rows]).mean()))
        mu = S.mean(axis=1)                                                       # (U,) 12-order mean
        for k in sd_mu:
            sd_mu[k].append(float(mu[pools[k]].std()))
    d_rho = np.subtract(rho["wide_distinct"], rho["narrow_distinct"])            # (n_prompts,)
    d_sd = np.subtract(sd_mu["wide_distinct"], sd_mu["narrow_distinct"])
    return {
        **{f"rho_mean_{k}": float(np.mean(v)) for k, v in rho.items()},
        "n_prompts_intersection": len(rho["intersection"]),
        **{f"sd_mu_mean_{k}": float(np.mean(v)) for k, v in sd_mu.items()},
        "n_prompts_wide_distinct_rho_lower": int((d_rho < 0).sum()),
        "n_prompts_wide_distinct_sd_mu_lower": int((d_sd < 0).sum()),
        "spearman_d_rho_vs_d_sd_mu_distinct": float(spearmanr(d_rho, d_sd)[0]),
        "n_orders_differ": int(gains.size), "n_wide_better": int((gains > 0).sum()),
        "n_wide_worse": int((gains < 0).sum()), "n_tie": int((gains == 0).sum()),
        "n_prompts_any_order_differs": int(sum(bool(p["diff_orders"]) for p in per_prompt)),
    }


# ---------------------------------------------------------------------------------------------
# epsilon
# ---------------------------------------------------------------------------------------------

def run_epsilon(a) -> None:
    run = load_result(a.results_dir / a.pool_file)
    T, L = run["config"]["T"], run["config"]["prompt_len"]
    model = mdlm.load_model()
    # n_ref orders revealing the prompt first, then a uniform permutation of the rest (CUDA RNG).
    g = torch.Generator(device=DEVICE).manual_seed(a.order_seed)
    tail = torch.rand(a.n_ref, T - L, device=DEVICE, generator=g).argsort(dim=1) + L
    orders = torch.cat([torch.arange(L, device=DEVICE).expand(a.n_ref, L), tail], dim=1)     # (n_ref, T)
    rng = np.random.default_rng(a.resample_seed)

    per_prompt = []
    for i, modes in enumerate(run["result"]["modes"]):
        pool = sorted({tuple(m) for m in modes})
        lp = mdlm.score_pool(model, torch.tensor(pool, device=DEVICE), orders, a.batch_size)  # (C, n_ref) fp32
        M_emp, rates = empirical_M(lp, rng, a.delta, a.M_grid, a.n_resample)
        per_prompt.append({"pool": [list(c) for c in pool], "lp": lp.tolist(), "M_emp": M_emp,
                           "agreement_rates": rates, **mdlm.disagreement_stats(lp, a.delta)})
        log.info("epsilon %d/%d |C|=%d eps_hat=%.3f delta_top=%.4f M_emp=%s", i + 1, len(run["result"]["modes"]),
                 len(pool), per_prompt[-1]["eps_hat_mean"], per_prompt[-1]["delta_top"], M_emp)
    result = {"orders": orders.tolist(), "per_prompt": per_prompt,
              "summary": epsilon_summary(per_prompt, a.M_grid, a.delta)}
    log.info("summary %s", result["summary"])
    save_result(a.results_dir / epsilon_name(a), result, vars_config(a), overwrite=a.overwrite)


def epsilon_summary(per_prompt: list[dict], M_grid: list[int], delta: float) -> dict:
    """Pool-level statistics over prompts with |C| >= 2. Non-reaching prompts count as M_emp > max(M_grid)."""
    rows = [p for p in per_prompt if p["pool_size"] >= 2]
    col = lambda k: np.array([r[k] for r in rows], dtype=float)
    m_emp = np.array([np.inf if r["M_emp"] is None else r["M_emp"] for r in rows])
    reached = m_emp[np.isfinite(m_emp)]
    med = float(np.median(m_emp))     # inf when the median falls among non-reaching prompts
    return {
        "n_prompts": len(rows), "eps_over_absmu_mean": float(col("eps_over_absmu").mean()),
        "std_sigma_mean": float(col("std_sigma_mean").mean()),
        "eps_hat_mean_mean": float(col("eps_hat_mean").mean()),
        "eps_hat_max_mean": float(col("eps_hat_max").mean()), "eps_hat_max_median": float(np.median(col("eps_hat_max"))),
        "delta_min_median": float(np.median(col("delta_min"))), "delta_top_median": float(np.median(col("delta_top"))),
        "delta_top_se_median": float(np.median(col("delta_top_se"))),
        "n_delta_top_above_2se": int((col("delta_top") > 2 * col("delta_top_se")).sum()),
        "M_pred_min_median": float(np.median(col("M_pred_min"))), "M_pred_top_median": float(np.median(col("M_pred_top"))),
        "M_emp_median_reached_only": float(np.median(reached)) if reached.size else None,
        "n_reached": int(reached.size), "M_emp_median_all": None if np.isinf(med) else med,
        "M_emp_median_all_censored": bool(np.isinf(med)), "M_grid_max": max(M_grid),
        "agreement_by_M": {M: float(np.mean([r["agreement_rates"][M] for r in rows])) for M in M_grid},
        "target_agreement": 1 - delta,
    }


# ---------------------------------------------------------------------------------------------
# infill
# ---------------------------------------------------------------------------------------------

def run_infill(a) -> None:
    model, tok = mdlm.load_model(), mdlm.load_tokenizer()
    T = a.pre + a.span + a.suf
    passages = mdlm.wikitext_passages(tok, a.n_examples, T, min_words=2 * T, seed=a.passage_seed)
    span = list(range(a.pre, a.pre + a.span))
    span_orders = [list(p) for p in itertools.permutations(span)]           # [0] = L2R, [-1] = R2L
    g = torch.Generator(device=DEVICE).manual_seed(a.sample_seed)
    rng = np.random.default_rng(a.order_seed)
    arms = ["uniform_pick", "single_order", *[f"oms_M{M}" for M in a.Ms], *[f"beam_B{B}" for B in a.beam_widths],
            "oracle"]
    metrics = {arm: [] for arm in arms}                                     # arm -> (n, 3) em, acc, f1
    pool_size, beam_forwards, true_span_lp = [], {f"beam_B{B}": [] for B in a.beam_widths}, []

    t0 = time.time()
    for i, ids in enumerate(passages):
        truth = torch.tensor(ids, device=DEVICE)
        ctx = truth.clone()
        ctx[span] = mdlm.MASK_ID
        true_span = ids[a.pre:a.pre + a.span]

        samples = mdlm.ancestral_infill(model, ctx, span, a.N, g)
        pool = torch.tensor(sorted({tuple(r) for r in samples.tolist()}), device=DEVICE)   # (U, T) distinct
        U = pool.size(0)
        orders = [np.array(span)[rng.permutation(a.span)] for _ in range(a.S)]
        lp = np.stack([mdlm.log_p_order(model, pool, torch.tensor(o, device=DEVICE).expand(U, a.span),
                                        ctx.expand(U, T), batch_size=64).cpu().numpy()
                       for o in orders], axis=1)                            # (U, S)
        sc = np.array([mdlm.span_metrics(c[a.pre:a.pre + a.span], true_span) for c in pool.tolist()])  # (U, 3)

        metrics["uniform_pick"].append(sc.mean(axis=0))
        metrics["single_order"].append(sc[lp.argmax(axis=0)].mean(axis=0))
        for M in a.Ms:
            picks = [int(lp[:, rng.choice(a.S, M, replace=False)].mean(axis=1).argmax()) for _ in range(a.n_subsets)]
            metrics[f"oms_M{M}"].append(sc[picks].mean(axis=0))
        for B in a.beam_widths:
            best, n_fwd = mdlm.beam_infill(model, ctx, B)
            metrics[f"beam_B{B}"].append(np.array(mdlm.span_metrics(best[span].tolist(), true_span)))
            beam_forwards[f"beam_B{B}"].append(n_fwd)
        metrics["oracle"].append(sc.max(axis=0))                             # max of each metric separately
        pool_size.append(U)
        true_span_lp.append(mdlm.log_p_order(
            model, truth.expand(len(span_orders), T), torch.tensor(span_orders, device=DEVICE),
            ctx.expand(len(span_orders), T), batch_size=64).tolist())
        if (i + 1) % 25 == 0:
            log.info("infill %d/%d |pool|=%d (%.0fs)", i + 1, len(passages), U, time.time() - t0)

    gen = a.N * a.span                                                      # sequence forward passes
    cost = {"uniform_pick": [gen] * len(passages), "oracle": [gen] * len(passages),
            "single_order": [gen + u * a.span for u in pool_size],
            **{f"oms_M{M}": [gen + u * M * a.span for u in pool_size] for M in a.Ms}, **beam_forwards}
    per_arm = {arm: {"em": [float(m[0]) for m in metrics[arm]], "acc": [float(m[1]) for m in metrics[arm]],
                     "f1": [float(m[2]) for m in metrics[arm]], "cost": cost[arm]} for arm in arms}
    result = {"span_orders": span_orders, "pool_size": pool_size, "per_arm": per_arm,
              "true_span_lp": true_span_lp,
              "summary": {arm: {k: float(np.mean(v[k])) for k in ("em", "acc", "f1", "cost")}
                          for arm, v in per_arm.items()}}
    log.info("summary %s", result["summary"])
    save_result(a.results_dir / infill_name(a), result, vars_config(a),
                timing={"total_s": time.time() - t0}, overwrite=a.overwrite)


# ---------------------------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------------------------

ARM_NAMES = {"uniform_pick": "uniform pick from the deduplicated pool",
             "single_order": "single-order rerank (mean over the S orders)",
             "oracle": "pool oracle (max of each metric separately)"}


def arm_name(arm: str) -> str:
    if arm.startswith("oms_M"):
        return f"OMS rerank, M={arm[5:]} (mean over random M-subsets of the S orders)"
    if arm.startswith("beam_B"):
        return f"beam search, adaptive top-prob order, B={arm[6:]}"
    return ARM_NAMES[arm]


def plot_phenomenon(res: dict, path: Path) -> None:
    """Fig. 2: CCDF of distinct argmaxes per prompt (left), pairwise Spearman rho (right)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nd = np.array([p["n_distinct"] for p in res["per_prompt"]])
    rho = np.concatenate([p["rho"] for p in res["per_prompt"]])
    K = len(res["beam_orders"])
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4.0))
    ks = np.arange(1, K + 2)
    surv = np.array([(nd >= k).mean() for k in ks])
    ax0.step(ks, surv, where="post", color="#1f77b4", linewidth=2.2)
    ax0.fill_between(ks, 0, surv, step="post", color="#1f77b4", alpha=0.25)
    k_mark = 5
    f_mark = float((nd >= k_mark).mean())
    ax0.axhline(f_mark, ls=":", color="black", alpha=0.5, linewidth=1.0)
    ax0.axvline(k_mark, ls=":", color="black", alpha=0.5, linewidth=1.0)
    ax0.scatter([k_mark], [f_mark], color="red", s=60, zorder=5)
    ax0.annotate(f"  $\\geq{k_mark}$ distinct modes on\n  {f_mark:.0%} of prompts", (k_mark, f_mark),
                 xytext=(k_mark + 1.5, f_mark - 0.10), fontsize=11)
    ax0.set_xlabel(f"# of distinct modes $k$ (across $K={K}$ orders)", fontsize=12)
    ax0.set_ylabel(r"fraction of prompts with $\geq k$ distinct modes", fontsize=12)
    ax0.set_xticks([1, 2] + list(range(4, K + 1, 4)))
    ax0.set_xlim(0.5, K + 0.5)
    ax0.set_ylim(0, 1.05)
    ax1.hist(rho, bins=30, weights=np.full_like(rho, 1.0 / len(rho)), edgecolor="black", color="#2ca02c", alpha=0.85)
    ax1.axvline(rho.mean(), ls="-", color="black", linewidth=2.0, label=f"mean $\\rho={rho.mean():.2f}$")
    ax1.set_xlabel(r"Spearman $\rho$ between decoding order pairs", fontsize=12)
    ax1.set_ylabel("frequency", fontsize=12)
    ax1.set_xlim(rho.min() - 0.05, 1.05)
    ax1.legend(fontsize=10, loc="upper left")
    for ax in (ax0, ax1):
        ax.tick_params(labelsize=11)
        ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()
    log.info("wrote %s", path)


def ci_text(x) -> str:
    lo, hi = bootstrap_ci(x)
    return f"{np.mean(x):+.4f} [{lo:+.4f}, {hi:+.4f}]"


def run_report(a) -> None:
    names = {"b96": phenomenon_name(default_args("phenomenon")),
             "b192": phenomenon_name(default_args("phenomenon", beam_width=192)),
             "rescore": rescore_name(default_args("rescore")), "epsilon": epsilon_name(default_args("epsilon")),
             "infill": infill_name(default_args("infill"))}
    R = {k: load_result(a.results_dir / v) for k, v in names.items()}
    src = lambda k: f"`{names[k]}`"
    plot_phenomenon(R["b96"]["result"], a.figure)
    P = {w: R[w]["result"]["summary"] for w in ("b96", "b192")}
    cfg = R["b96"]["config"]
    L, T = cfg["prompt_len"], cfg["T"]
    ckpt = mdlm.checkpoint_config()
    with torch.device("meta"):
        n_params = sum(p.numel() for p in mdlm.build_backbone(ckpt).parameters())
    out = ["# MDLM-OWT results",
           "", "Generated by `python -m experiments.mdlm_owt report` from the result files named in each section.",
           "", f"Model `{mdlm.MODEL_REPO}`@`{mdlm.MODEL_REVISION}` (inference port in `oms/mdlm.py`); tokenizer "
           f"`{mdlm.TOKENIZER_REPO}`@`{mdlm.TOKENIZER_REVISION}`; data `{mdlm.DATASET_REPO}`@`{mdlm.DATASET_REVISION}`, "
           f"file `{mdlm.DATASET_FILE}`. The checkpoint (App. E) has {n_params:,} parameters, {ckpt['n_blocks']} "
           f"DiT blocks, vocabulary {ckpt['vocab_size']:,} (GPT-2 BPE + [MASK]), time conditioning "
           f"{'on' if ckpt['time_conditioning'] else 'off'}.",
           "", "## Prompt selection (§3.3)", "",
           f"Prompts are the first {L} GPT-2 tokens of {cfg['n_prompts']} WikiText-103 validation lines with more than "
           f"{T} whitespace-separated words, chosen by a `np.random.RandomState({cfg['prompt_seed']})` shuffle of those "
           f"lines. Each sequence has T={T} positions: the {L} prompt tokens plus {T - L} positions filled by the model. "
           f"Beam orders reveal the prompt first; order 0 is left-to-right, order 1 right-to-left, the other "
           f"{cfg['K_orders'] - 2} permute the {T - L} filled positions uniformly (`RandomState({cfg['order_seed']})`). "
           f"The {cfg['K_score']} scoring orders are drawn the same way (`RandomState({cfg['score_seed']})`) and score "
           f"whole sequences from all-[MASK], so the prompt contributes a candidate-independent constant.",
           "", f"## §3.3, Fig. 2 (`{a.figure.name}`) and App. D beam-width table",
           "", f"Sources: b96 {src('b96')}, b192 {src('b192')}.", "",
           "| quantity | B=96 (paper) | B=192 (appendix) |", "|---|---|---|"]
    rows = [("prompts", "n_prompts", "{:d}"), ("mean # distinct argmaxes per prompt (of 16)", "n_distinct_mean", "{:.2f}"),
            ("fraction of prompts with >= 2 distinct argmaxes", "frac_ge2_distinct", "{:.2f}"),
            ("fraction of prompts with >= 5 distinct argmaxes (Fig. 2 annotation)", "frac_ge5_distinct", "{:.3f}"),
            ("# prompts with 16/16 distinct argmaxes", "n_prompts_all_distinct", "{:d}"),
            ("mean pairwise Hamming distance (of 64)", "hamming_mean", "{:.2f}"),
            ("mean pairwise Spearman rho across scoring orders", "rho_mean", "{:.3f}"),
            ("# (prompt, order pair) rho values", "rho_n_pairs", "{:d}"),
            ("fraction of order pairs with rho < 0.999", "frac_rho_pairs_below_0.999", "{:.3f}"),
            ("**degenerate modes:** mean distinct-1 of the 56 filled tokens", "distinct_1_mean", "{:.3f}"),
            ("fraction of argmaxes with distinct-1 < 0.2", "frac_distinct_1_below_0.2", "{:.3f}"),
            ("fraction of argmaxes = prompt + one token repeated 56 times", "frac_single_token_fill", "{:.3f}")]
    out += [f"| {label} | {fmt.format(P['b96'][k])} | {fmt.format(P['b192'][k])} |" for label, k, fmt in rows]

    rs = R["rescore"]["result"]["summary"]
    out += ["", f"### Beam width on a common pool (App. D; source {src('rescore')})", "",
            "The b96 and b192 pools are scored together, under the same 12 scoring orders. rho is the mean over "
            "prompts of the mean pairwise Spearman rho; pools with duplicates keep them, as in Fig. 2.", "",
            "| pool | mean rho |", "|---|---|",
            f"| b96 argmaxes (16 per prompt) | {rs['rho_mean_narrow']:.3f} |",
            f"| b192 argmaxes (16 per prompt) | {rs['rho_mean_wide']:.3f} |",
            f"| b96 distinct argmaxes | {rs['rho_mean_narrow_distinct']:.3f} |",
            f"| b192 distinct argmaxes | {rs['rho_mean_wide_distinct']:.3f} |",
            f"| union of both (common pool) | {rs['rho_mean_union']:.3f} |",
            f"| intersection (prompts with >= 3 shared candidates: {rs['n_prompts_intersection']}) "
            f"| {rs['rho_mean_intersection']:.3f} |", "",
            f"(prompt, order) pairs whose b96 and b192 argmaxes differ: {rs['n_orders_differ']} of "
            f"{P['b96']['n_prompts'] * cfg['K_orders']}, on {rs['n_prompts_any_order_differs']} prompts. Under the beam "
            f"order itself, the b192 argmax has higher log p_sigma on {rs['n_wide_better']} (a b96 search error that "
            f"b192 fixes), lower on {rs['n_wide_worse']}, equal on {rs['n_tie']}. Mean over prompts of the sd of "
            f"mu~ (12-order mean) across the 16 argmaxes: b96 {rs['sd_mu_mean_narrow']:.2f}, b192 "
            f"{rs['sd_mu_mean_wide']:.2f} nats; across the distinct argmaxes: b96 {rs['sd_mu_mean_narrow_distinct']:.2f}, "
            f"b192 {rs['sd_mu_mean_wide_distinct']:.2f} nats.", "",
            f"On the distinct pools, b192 has lower rho than b96 on {rs['n_prompts_wide_distinct_rho_lower']} of "
            f"{P['b96']['n_prompts']} prompts and a smaller sd of mu~ on {rs['n_prompts_wide_distinct_sd_mu_lower']}. "
            f"Across prompts, the change in rho tracks the change in sd of mu~ (Spearman "
            f"{rs['spearman_d_rho_vs_d_sd_mu_distinct']:.2f}), as restriction of range predicts. This is an "
            f"association across prompts, not a controlled test."]

    E = R["epsilon"]
    es, ec = E["result"]["summary"], E["config"]
    m_all = f"{es['M_emp_median_all']:.0f}" if es["M_emp_median_all"] is not None else f"> {es['M_grid_max']}"
    m_reached = "none reach it" if es["M_emp_median_reached_only"] is None else f"{es['M_emp_median_reached_only']:.0f}"
    out += ["", f"## eps / Delta / M (not in the paper; source {src('epsilon')})", "",
            f"Each prompt's distinct b96 argmaxes are scored under S = {ec['n_ref']} sampled orders (prompt first). "
            f"eps_hat is the half-range over those S orders, a lower bound on the eps of Eq. (3) and Prop. 3. M_emp is the "
            f"smallest M in {ec['M_grid']} whose M-order estimate (orders resampled with replacement from the S) "
            f"picks the S-order winner in >= {1 - ec['delta']:.0%} of {ec['n_resample']} resamples.", "",
            "| quantity | value |", "|---|---|",
            f"| prompts with >= 2 distinct candidates | {es['n_prompts']} |",
            f"| eps_hat / abs(mu~), mean over candidates and prompts | {es['eps_over_absmu_mean']:.1%} |",
            f"| std of log p_sigma across orders, mean (nats) | {es['std_sigma_mean']:.2f} |",
            f"| eps_hat of the pool (max over candidates), mean / median over prompts (nats; lower bound, S={ec['n_ref']}) "
            f"| {es['eps_hat_max_mean']:.2f} / {es['eps_hat_max_median']:.2f} |",
            f"| Delta_min (closest pair), median | {es['delta_min_median']:.3g} |",
            f"| Delta_top (best - second), median; median paired SE | {es['delta_top_median']:.3g}; "
            f"{es['delta_top_se_median']:.3g} |",
            f"| prompts with Delta_top > 2 SE | {es['n_delta_top_above_2se']} of {es['n_prompts']} |",
            f"| Prop. 3 M with Delta_min, median | {es['M_pred_min_median']:.2g} |",
            f"| Prop. 3 M with Delta_top, median | {es['M_pred_top_median']:.2g} |",
            f"| M_emp median over prompts that reach the target ({es['n_reached']} of {es['n_prompts']}) "
            f"| {m_reached} |",
            f"| M_emp median over all prompts (non-reaching = > {es['M_grid_max']}) | {m_all} |",
            "| mean top-1 agreement with the S-order winner, by M | "
            + ", ".join(f"M={M}: {v:.3f}" for M, v in es["agreement_by_M"].items()) + " |"]

    I = R["infill"]
    ir, ic = I["result"], I["config"]
    arms = list(ir["per_arm"])
    out += ["", f"## §5.4, Table 4: text infilling (source {src('infill')})", "",
            f"{ic['n_examples']} WikiText-103 validation passages of {ic['pre'] + ic['span'] + ic['suf']} tokens "
            f"(first tokens of lines with more than {2 * (ic['pre'] + ic['span'] + ic['suf'])} words, "
            f"`RandomState({ic['passage_seed']})` shuffle); the {ic['span']} tokens after the first {ic['pre']} are "
            f"masked. The pool is {ic['N']} ancestral samples (each over its own uniform random span order, "
            f"temperature 1, [MASK] excluded), deduplicated (mean size {np.mean(ir['pool_size']):.1f}). Reranking "
            f"arms score the pool's span given the context under S = {ic['S']} random span orders. Cost is in "
            f"sequence forward passes per passage; beam search costs 1 + {ic['span'] - 1}B.", "",
            "| arm | fwd/passage | exact match | token acc | F1 +- SE |", "|---|---|---|---|---|"]
    for arm in arms:
        v = ir["per_arm"][arm]
        out.append(f"| {arm_name(arm)} | {np.mean(v['cost']):.0f} | {np.mean(v['em']):.3f} | {np.mean(v['acc']):.3f} "
                   f"| {np.mean(v['f1']):.3f} +- {bootstrap_se(v['f1']):.3f} |")
    f1 = {arm: np.array(ir["per_arm"][arm]["f1"]) for arm in arms}
    out += ["", "Paired F1 differences over passages (mean, 95% bootstrap CI):", ""]
    pairs = [(f"oms_M{M}", "single_order") for M in ic["Ms"]] + [("single_order", "uniform_pick")] + \
            [(f"beam_B{B}", "single_order") for B in ic["beam_widths"]]
    out += [f"- {x} - {y}: {ci_text(f1[x] - f1[y])}" for x, y in pairs]
    lp = np.array(ir["true_span_lp"])                                       # (n, span!)
    dev = lp - lp.mean(axis=1, keepdims=True)
    rank = 1 + (lp > lp[:, [0]]).sum(axis=1)
    out += ["", f"True span under all {lp.shape[1]} span orders (order 0 = L2R, last = R2L): L2R attains the "
            f"highest log-likelihood of the true span on {int((lp[:, 0] == lp.max(axis=1)).sum())} of {len(lp)} "
            f"passages (chance {len(lp) / lp.shape[1]:.1f}); mean rank of L2R {rank.mean():.2f} of {lp.shape[1]}; "
            f"L2R minus the {lp.shape[1]}-order mean {ci_text(dev[:, 0])} nats; R2L minus the mean "
            f"{ci_text(dev[:, -1])} nats; std across orders, mean over passages {lp.std(axis=1, ddof=1).mean():.2f} nats."]
    (a.results_dir / "tables.md").write_text("\n".join(out) + "\n")
    log.info("wrote %s", a.results_dir / "tables.md")


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------

def vars_config(a) -> dict:
    cfg = {k: v for k, v in vars(a).items() if k not in ("func", "overwrite", "results_dir")}
    return {**cfg, "assets": {"model": [mdlm.MODEL_REPO, mdlm.MODEL_REVISION],
                              "tokenizer": [mdlm.TOKENIZER_REPO, mdlm.TOKENIZER_REVISION],
                              "dataset": [mdlm.DATASET_REPO, mdlm.DATASET_REVISION, mdlm.DATASET_FILE]}}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, func, help):
        s = sub.add_parser(name, help=help)
        s.set_defaults(func=func)
        s.add_argument("--results_dir", type=Path, default=OUT_DIR)
        s.add_argument("--overwrite", action="store_true", help="replace an existing result file")
        return s

    s = add("phenomenon", run_phenomenon, "per-order beam-search argmaxes and ranking disagreement")
    s.add_argument("--n_prompts", type=int, default=30)
    s.add_argument("--prompt_len", type=int, default=8)
    s.add_argument("--T", type=int, default=64, help="total length: prompt plus filled positions")
    s.add_argument("--K_orders", type=int, default=16, help="beam-search orders per prompt")
    s.add_argument("--K_score", type=int, default=12, help="fresh scoring orders for the rank correlations")
    s.add_argument("--beam_width", type=int, default=96)
    s.add_argument("--prompt_seed", type=int, default=7, help="shuffle of the WikiText paragraphs")
    s.add_argument("--order_seed", type=int, default=11, help="random beam-search orders")
    s.add_argument("--score_seed", type=int, default=12, help="scoring orders")
    s.add_argument("--batch_size", type=int, default=16,
                   help="scoring chunk; changes only fp rounding. 16 reproduces the paper's b96 run bit for bit "
                   "(its b192 run used 8)")

    s = add("rescore", run_rescore, "score the union of two pools under the same orders")
    s.add_argument("--pool_files", nargs=2, help="two phenomenon results with the same prompts and "
                   "orders, narrow beam first (default: those of the default arguments at widths 96 and 192)")
    s.add_argument("--batch_size", type=int, default=32, help="scoring chunk (changes only fp rounding)")

    s = add("epsilon", run_epsilon, "eps, Delta and M on the b96 pools")
    s.add_argument("--pool_file", help="phenomenon result (default: that of the default arguments)")
    s.add_argument("--n_ref", type=int, default=32, help="S, the number of sampled orders")
    s.add_argument("--delta", type=float, default=0.05)
    s.add_argument("--M_grid", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    s.add_argument("--n_resample", type=int, default=400)
    s.add_argument("--order_seed", type=int, default=11, help="the n_ref orders (CUDA generator)")
    s.add_argument("--resample_seed", type=int, default=11, help="order resampling for empirical M")
    s.add_argument("--batch_size", type=int, default=32, help="scoring chunk (changes only fp rounding)")

    s = add("infill", run_infill, "text infilling arms and the true-span order test")
    s.add_argument("--n_examples", type=int, default=300)
    s.add_argument("--pre", type=int, default=24)
    s.add_argument("--span", type=int, default=4)
    s.add_argument("--suf", type=int, default=24)
    s.add_argument("--N", type=int, default=64, help="ancestral samples per passage (before dedup)")
    s.add_argument("--S", type=int, default=16, help="random span orders for single-order and OMS scoring")
    s.add_argument("--Ms", type=int, nargs="+", default=[4, 16])
    s.add_argument("--n_subsets", type=int, default=16, help="random M-subsets of the S orders per passage")
    s.add_argument("--beam_widths", type=int, nargs="+", default=[16, 64, 256])
    s.add_argument("--passage_seed", type=int, default=17, help="shuffle of the WikiText paragraphs")
    s.add_argument("--sample_seed", type=int, default=17, help="ancestral sampling (CUDA generator)")
    s.add_argument("--order_seed", type=int, default=17, help="scoring orders and OMS subsets")

    s = add("report", run_report, "tables.md and the Fig. 2 panel")
    s.add_argument("--figure", type=Path, default=FIG_PATH)
    return p


def main() -> None:
    a = resolve_inputs(build_parser().parse_args())
    setup(0)  # determinism; every random draw below uses its own explicitly seeded generator
    if a.command != "report" and DEVICE != "cuda":
        raise SystemExit("MDLM-OWT runs need CUDA: the model computes in bf16 autocast on GPU")
    a.func(a)


if __name__ == "__main__":
    main()
