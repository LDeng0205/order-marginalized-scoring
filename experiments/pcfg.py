"""PCFG experiments: Sec. 3.2 (Fig. 1), Sec. 5.1 (Table 1) and their appendix material.

Subcommands, in the order scripts/pcfg.sh runs them (each writes one JSON to results/pcfg/):

    train       train the 201,344-parameter MDM and save checkpoints/mdm_hard.pt;
                App. "PCFG MDM training" and "Training curves" (Fig. pcfg_training_curve)
    phenomenon  beam-search argmax of 128 length-4 prompts x 16 orders, plus the exact data mode;
                beam 48: Sec. 3.2 and Fig. 1; beam 96: App. "Beam-width sensitivity"
    rerank      OMS-rerank of each prompt's 16-candidate pool with M = 1..32 shared orders,
                5 scoring-order seeds; Table 1 (with the M = 1 row and paired CIs)
    epsilon     log p_sigma of every pool member under S = 256 orders: eps, Delta, empirical M
    fit         order-averaged model NLL vs exact data NLL on held-out data (model-fit check)
    report      results/pcfg/tables.md, results/figures/pcfg_{phenomenon,training_curve}.png

Defaults are the paper's settings and seeds (PAPER_SEEDS).
"""
from __future__ import annotations

import argparse
import dataclasses
import logging
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from oms import pcfg  # noqa: E402
from oms.models import MDMTransformer, param_count  # noqa: E402
from oms.orders import log_p_sigma_batch, mdm_map_fixed_order_beam_bulk, random_orders  # noqa: E402
from oms.stats import bootstrap_ci, bootstrap_se  # noqa: E402
from oms.utils import CHECKPOINT_DIR, DEVICE, RESULTS_DIR, file_sha256, load_result, save_result, setup  # noqa: E402

log = logging.getLogger("pcfg")
OUT, FIG = RESULTS_DIR / "pcfg", RESULTS_DIR / "figures"
T = pcfg.SEQ_LEN

PAPER_SEEDS = dict(data=42, train=42, prompts=7, orders=11, rerank=(23, 7, 42, 1, 2026), epsilon=11, fit=0)
TRAIN_HP = dict(epochs=200, batch_size=512, lr=3e-4, weight_decay=1e-4, eval_every=5, val_mc=8, min_improvement=1e-3)
PROMPT_LEN, N_PROMPTS, N_ORDERS = 4, 128, 16  # distinct length-4 val prefixes x (L2R, reverse, 14 random) orders
BEAM_MAX_BATCH = 32_768                         # beam states per forward pass, as in the paper's runs
RERANK_MS = (1, 2, 4, 8, 16, 32)                # M < 32 uses the first M of the 32 scoring orders
EPS_ORDERS, EPS_DELTA = 256, 0.05               # S sampled orders; 1 - delta agreement target for M_emp
FIT_ORDERS = 16                                 # independent orders per sequence for the model NLL
N_BOOT = 10_000                                 # bootstrap resamples (seed 0) for every SE / CI


def train_name(seed: int, data_seed: int) -> str:
    return f"train_seed{seed}_dseed{data_seed}"


def pool_name(beam_width: int, prompt_seed: int, order_seed: int) -> str:
    return f"phenomenon_beam{beam_width}_pseed{prompt_seed}_oseed{order_seed}"


def rerank_name(pool: str, seeds) -> str:
    return f"rerank_{pool.removeprefix('phenomenon_')}_seeds{'-'.join(map(str, seeds))}"


def epsilon_name(pool: str, seed: int) -> str:
    return f"epsilon_{pool.removeprefix('phenomenon_')}_S{EPS_ORDERS}_seed{seed}"


def fit_name(seed: int, data_seed: int) -> str:
    return f"fit_M{FIT_ORDERS}_seed{seed}_dseed{data_seed}"


def _out_path(name: str, overwrite: bool) -> Path:
    path = OUT / f"{name}.json"
    if path.exists() and not overwrite:  # fail before computing, not after
        raise FileExistsError(f"{path} exists; pass --overwrite to replace it")
    return path


def _ckpt_config(args) -> dict:
    return {"checkpoint_sha256": file_sha256(args.checkpoint)}


# ----------------------------------------------------------------------------- train

def order_sd_ratio(model, val: torch.LongTensor, n: int = 100, K: int = 16) -> float:
    """Training diagnostic: mean over n random val sequences of Std/|mean| of log p_sigma(x) over K
    shared random orders. Kept because it draws from the RNGs exactly as the paper's run did."""
    x = val[torch.randperm(len(val))[:n]]
    lp = pcfg.score_under_orders(model, x, random_orders(K, T, DEVICE))          # (n, K)
    return float((lp.std(axis=1, ddof=1) / np.abs(lp.mean(axis=1))).mean())


def cmd_train(args):
    setup(args.seed)
    out = _out_path(train_name(args.seed, args.data_seed), args.overwrite)
    ckpt_path = Path(args.checkpoint)
    if ckpt_path.exists() and not args.overwrite:
        raise FileExistsError(f"{ckpt_path} exists; pass --overwrite to replace it")
    hp = dict(TRAIN_HP, epochs=args.epochs)
    splits = pcfg.make_splits(args.data_seed)
    train, val = splits["train"].to(DEVICE), splits["val"].to(DEVICE)
    model = MDMTransformer(pcfg.MODEL_CFG).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    loader = DataLoader(TensorDataset(train), batch_size=hp["batch_size"], shuffle=True)

    history, best_val, best_epoch, best_state = [], float("inf"), -1, None
    t0 = time.time()
    for epoch in range(1, hp["epochs"] + 1):
        model.train()
        total = 0.0
        for (xb,) in loader:
            loss = pcfg.subs_loss(model, xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        if epoch == 1 or epoch % hp["eval_every"] == 0 or epoch == hp["epochs"]:
            val_loss = pcfg.validation_loss(model, val, n_mc=hp["val_mc"])
            history.append({"epoch": epoch, "train_loss": total / len(train), "val_loss": val_loss,
                            "order_sd_ratio": order_sd_ratio(model, val)})
            log.info("epoch %3d | train %.3f | val %.3f | sd ratio %.4f", epoch, history[-1]["train_loss"],
                     val_loss, history[-1]["order_sd_ratio"])
            if val_loss < best_val - hp["min_improvement"]:
                best_val, best_epoch = val_loss, epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    train_seconds = time.time() - t0

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": best_state, "cfg": dataclasses.asdict(pcfg.MODEL_CFG), "epoch": best_epoch,
                "val_loss": best_val}, ckpt_path)
    log.info("best val loss %.3f at epoch %d -> %s", best_val, best_epoch, ckpt_path)
    config = {"seed": args.seed, "data_seed": args.data_seed, **hp, "model": dataclasses.asdict(pcfg.MODEL_CFG),
              "n_train": len(train), "n_val": len(val), "loss": "NELBO (weight 1/t)"}
    result = {"param_count": param_count(model), "best_epoch": best_epoch, "best_val_loss": best_val,
              "history": history, "checkpoint_sha256": file_sha256(ckpt_path)}
    save_result(out, result, config, timing={"train_seconds": train_seconds}, overwrite=args.overwrite)


# ----------------------------------------------------------------------------- phenomenon

def distinct_prefixes(val: torch.LongTensor, length: int, n: int) -> list[list[int]]:
    """The first n distinct length-`length` prefixes of val in a torch.randperm order."""
    seen, prompts = set(), []
    for i in torch.randperm(len(val)).tolist():
        prefix = tuple(val[i, :length].tolist())
        if prefix not in seen:
            seen.add(prefix)
            prompts.append(list(prefix))
            if len(prompts) == n:
                break
    return prompts


def cmd_phenomenon(args):
    setup(args.prompt_seed)
    out = _out_path(pool_name(args.beam_width, args.prompt_seed, args.order_seed), args.overwrite)
    prompts = distinct_prefixes(pcfg.make_splits(args.data_seed)["val"], PROMPT_LEN, N_PROMPTS)
    torch.manual_seed(args.order_seed)
    orders = [list(range(T)), list(reversed(range(T)))] + random_orders(N_ORDERS - 2, T, DEVICE).cpu().tolist()
    model = pcfg.load_model(args.checkpoint)

    pairs = [(p, o) for p in prompts for o in orders]                             # prompt-major
    t0 = time.time()
    flat_modes, flat_scores, _ = mdm_map_fixed_order_beam_bulk(
        model, [o for _, o in pairs], T, [dict(enumerate(p)) for p, _ in pairs],
        beam_width=args.beam_width, max_batch=BEAM_MAX_BATCH)
    beam_seconds = time.time() - t0
    modes = [flat_modes[i * N_ORDERS:(i + 1) * N_ORDERS] for i in range(len(prompts))]     # (P, K, T)
    scores = [flat_scores[i * N_ORDERS:(i + 1) * N_ORDERS] for i in range(len(prompts))]   # (P, K)
    data_modes, certified = zip(*[pcfg.data_mode(p) for p in prompts])

    n_distinct = np.array([len({tuple(m) for m in pm}) for pm in modes])                    # (P,)
    n_match = np.array([sum(m == dm for m in pm) for pm, dm in zip(modes, data_modes)])     # (P,)
    summary = {
        "n_prompts": len(prompts), "n_ge2_distinct": int((n_distinct >= 2).sum()),
        "frac_ge2_distinct": float((n_distinct >= 2).mean()), "frac_all_agree": float((n_distinct == 1).mean()),
        "mean_distinct": float(n_distinct.mean()), "median_distinct": float(np.median(n_distinct)),
        "max_distinct": int(n_distinct.max()), "n_all_distinct": int((n_distinct == N_ORDERS).sum()),
        "mean_match": float(n_match.mean()), "frac_no_match": float((n_match == 0).mean()),
        "frac_all_match": float((n_match == N_ORDERS).mean()), "oracle": float((n_match > 0).mean()),
        "n_data_mode_certified": int(sum(certified)),
    }
    log.info("beam %d: %s", args.beam_width, summary)
    config = {"beam_width": args.beam_width, "prompt_seed": args.prompt_seed, "order_seed": args.order_seed,
              "data_seed": args.data_seed, "prompt_len": PROMPT_LEN, "n_prompts": N_PROMPTS,
              "n_orders": N_ORDERS, "beam_max_batch": BEAM_MAX_BATCH, **_ckpt_config(args)}
    result = {"summary": summary, "prompts": prompts, "orders": orders, "modes": modes, "beam_scores": scores,
              "data_modes": list(data_modes), "data_mode_certified": list(certified),
              "n_distinct": n_distinct, "n_match": n_match}
    save_result(out, result, config, timing={"beam_seconds": beam_seconds}, overwrite=args.overwrite)


# ----------------------------------------------------------------------------- rerank (Table 1)

def _mean_ci(x) -> dict:
    lo, hi = bootstrap_ci(x, n_boot=N_BOOT, seed=0)
    return {"mean": float(np.mean(x)), "ci95": [lo, hi]}


def cmd_rerank(args):
    out = _out_path(rerank_name(args.pool, args.seeds), args.overwrite)
    orders = {}
    for seed in args.seeds:                                                        # one replicate per seed
        setup(seed)
        orders[seed] = random_orders(max(RERANK_MS), T, DEVICE)                   # (32, T)
    pool = load_result(OUT / f"{args.pool}.json")
    modes = torch.tensor(pool["result"]["modes"])                                 # (P, K, T)
    P, K, _ = modes.shape
    hit = (modes == torch.tensor(pool["result"]["data_modes"])[:, None]).all(-1).numpy()  # (P, K)
    model = pcfg.load_model(args.checkpoint)

    replicates = []
    for seed in args.seeds:
        scores = pcfg.score_under_orders(model, modes.reshape(P * K, T), orders[seed]).reshape(P, K, -1)  # (P, K, 32)
        chosen = {str(M): scores[:, :, :M].mean(axis=2).argmax(axis=1) for M in RERANK_MS}                # (P,)
        replicates.append({"seed": seed, "orders": orders[seed], "chosen": chosen,
                           "hit_rate": {M: float(hit[np.arange(P), c].mean()) for M, c in chosen.items()}})
    prompt_hit = {M: np.mean([hit[np.arange(P), r["chosen"][M]] for r in replicates], axis=0)  # (P,) mean over seeds
                  for M in replicates[0]["chosen"]}
    baseline_prompt, sigma_hit = hit.mean(axis=1), hit.mean(axis=0)               # (P,), (K,)
    oracle = float(hit.any(axis=1).mean())
    n = len(args.seeds)
    table = {"baseline": {"mean": float(sigma_hit.mean()), "se_over_orders": bootstrap_se(sigma_hit, N_BOOT, seed=0),
                          "se_over_prompts": bootstrap_se(baseline_prompt, N_BOOT, seed=0),
                          "rel_gap": (oracle - float(sigma_hit.mean())) / oracle},
             "oracle": oracle}
    for M in prompt_hit:
        rates = np.array([r["hit_rate"][M] for r in replicates])                  # (n_seeds,)
        table[f"M{M}"] = {"mean": float(rates.mean()), "std": float(rates.std(ddof=1)),
                          "se": float(rates.std(ddof=1) / np.sqrt(n)), "rel_gap": (oracle - rates.mean()) / oracle,
                          "minus_M1": _mean_ci(prompt_hit[M] - prompt_hit["1"]),
                          "minus_baseline": _mean_ci(prompt_hit[M] - baseline_prompt)}
    per_sigma = {"hit_rate": sigma_hit, "l2r": float(sigma_hit[0]), "reverse": float(sigma_hit[1]),
                 "min": float(sigma_hit.min()), "max": float(sigma_hit.max())}
    log.info("Table 1: %s", {k: v["mean"] if isinstance(v, dict) else v for k, v in table.items()})
    config = {"pool": args.pool, "pool_config": pool["config"], "seeds": args.seeds, "Ms": RERANK_MS,
              "n_boot": N_BOOT, "bootstrap_seed": 0, **_ckpt_config(args)}
    result = {"table": table, "per_sigma": per_sigma, "candidate_hits": hit, "replicates": replicates}
    save_result(out, result, config, overwrite=args.overwrite)


# ----------------------------------------------------------------------------- epsilon / Delta

def _describe(values) -> dict:
    v = np.array([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    return {"mean": float(v.mean()), "median": float(np.median(v)), "p10": float(np.percentile(v, 10)),
            "p90": float(np.percentile(v, 90)), "max": float(v.max()), "n": int(v.size)}


def _finite_or_none(v) -> float | None:
    return float(v) if np.isfinite(v) else None


def cmd_epsilon(args):
    setup(args.seed)
    out = _out_path(epsilon_name(args.pool, args.seed), args.overwrite)
    orders = random_orders(EPS_ORDERS, T, DEVICE)                                 # (S, T), shared by all pools
    rng = np.random.default_rng(args.seed)                                        # resamples orders for M_emp
    pool = load_result(OUT / f"{args.pool}.json")
    model = pcfg.load_model(args.checkpoint)

    per_prompt = []
    for modes, dm in zip(pool["result"]["modes"], pool["result"]["data_modes"]):
        cands = sorted({tuple(m) for m in modes} | {tuple(dm)})                  # distinct argmaxes + data mode
        lp = pcfg.score_under_orders(model, torch.tensor(cands), orders).astype(np.float64)  # (C, S)
        per_prompt.append({"candidates": cands, "log_p": lp, **pcfg.pool_disagreement(lp, rng, EPS_DELTA)})

    multi = [r for r in per_prompt if r["pool_size"] >= 2]
    keys = ["eps_half_range_max", "eps_half_range_mean", "eps_max_dev_max", "std_sigma_mean", "eps_over_absmu",
            "mu_se_mean", "delta_closest", "delta_top", "delta_top_se", "M_pred_closest", "M_pred_top"]
    m_emp = np.array([np.inf if r["M_emp"] is None else r["M_emp"] for r in multi])
    reached = m_emp[np.isfinite(m_emp)]
    ratio = [np.log10(r["M_pred_top"] / r["M_emp"]) for r in multi if r["M_emp"] and r["M_pred_top"]]
    summary = {
        "n_prompts": len(per_prompt), "n_multi": len(multi), **{k: _describe([r[k] for r in multi]) for k in keys},
        "agreement_by_M": np.mean([r["agreement_by_M"] for r in multi], axis=0),
        # over all prompts, a prompt that never reaches 1 - delta counts as M = inf (stored as None)
        "M_emp_n_reached": int(reached.size), "M_emp_median_all": _finite_or_none(np.median(m_emp)),
        "M_emp_p90_all": _finite_or_none(np.percentile(m_emp, 90)), "M_emp_median_reached": float(np.median(reached)),
        "M_emp_p90_reached": float(np.percentile(reached, 90)),
        "frac_delta_top_below_2se": float(np.mean([r["delta_top"] < 2 * r["delta_top_se"] for r in multi])),
        "log10_M_pred_top_over_M_emp": _describe(ratio),
    }
    log.info("eps/Delta summary: %s", summary)
    config = {"pool": args.pool, "pool_config": pool["config"], "seed": args.seed, "n_orders": EPS_ORDERS,
              "delta": EPS_DELTA, "Ms": pcfg.M_GRID, "n_resample": pcfg.N_RESAMPLE, **_ckpt_config(args)}
    save_result(out, {"summary": summary, "orders": orders, "per_prompt": per_prompt}, config, overwrite=args.overwrite)


# ----------------------------------------------------------------------------- model fit

def cmd_fit(args):
    setup(args.seed)
    out = _out_path(fit_name(args.seed, args.data_seed), args.overwrite)
    splits = {k: v for k, v in pcfg.make_splits(args.data_seed).items() if k != "train"}
    orders = {k: random_orders(len(x) * FIT_ORDERS, T, DEVICE) for k, x in splits.items()}  # i.i.d. per (x, draw)
    model = pcfg.load_model(args.checkpoint)
    result = {}
    for k, x in splits.items():
        xs = x.repeat_interleave(FIT_ORDERS, dim=0).to(DEVICE)                   # (n * M, T)
        lp = torch.cat([log_p_sigma_batch(model, xs[s:s + 8192], orders[k][s:s + 8192]).cpu()
                        for s in range(0, len(xs), 8192)])
        mu_hat = lp.double().numpy().reshape(len(x), FIT_ORDERS).mean(axis=1)   # (n,) mu^_M(x)
        true_lp = pcfg.log_prob(x.numpy())                                       # (n,) exact log p(x)
        gap = true_lp - mu_hat                                                   # (n,) unbiased for E_sigma KL
        result[k] = {"n": len(x), "true_nll": float(-true_lp.mean()), "model_nll": float(-mu_hat.mean()),
                     "model_nll_se": float(mu_hat.std(ddof=1) / np.sqrt(len(x))),
                     "gap": float(gap.mean()), "gap_se": float(gap.std(ddof=1) / np.sqrt(len(x))),
                     "gap_per_token": float(gap.mean() / T), "mu_hat": mu_hat, "true_log_p": true_lp}
        log.info("%s: true NLL %.3f, model NLL %.3f, gap %.3f +- %.3f nats/seq", k, result[k]["true_nll"],
                 result[k]["model_nll"], result[k]["gap"], result[k]["gap_se"])
    config = {"seed": args.seed, "data_seed": args.data_seed, "orders_per_sequence": FIT_ORDERS, **_ckpt_config(args)}
    save_result(out, result, config, overwrite=args.overwrite)


# ----------------------------------------------------------------------------- report

def plot_phenomenon(n_distinct: np.ndarray, n_match: np.ndarray, K: int, path: Path) -> None:
    """Fig. 1. Left: fraction of prompts with >= k distinct per-order argmaxes. Right: distribution over
    prompts of the fraction of orders whose argmax is the data mode."""
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4.0))
    ks = np.arange(1, K + 2)
    surv = np.array([(n_distinct >= k).mean() for k in ks])
    ax0.step(ks, surv, where="post", color="#1f77b4", linewidth=2.2)
    ax0.fill_between(ks, 0, surv, step="post", color="#1f77b4", alpha=0.25)
    f_ge2 = float((n_distinct >= 2).mean())
    ax0.axhline(f_ge2, ls=":", color="black", alpha=0.5, linewidth=1.0)
    ax0.axvline(2, ls=":", color="black", alpha=0.5, linewidth=1.0)
    ax0.scatter([2], [f_ge2], color="red", s=60, zorder=5)
    ax0.annotate(f"  $\\geq$2 distinct modes on\n  {f_ge2:.0%} of prompts", (2, f_ge2), xytext=(4, f_ge2 + 0.04),
                 fontsize=11)
    ax0.set_xlabel(f"# of distinct modes $k$ (across $K={K}$ orders)", fontsize=12)
    ax0.set_ylabel(r"fraction of prompts with $\geq k$ distinct modes", fontsize=12)
    ax0.set_xticks([1, 2] + list(range(4, K + 1, 4)))
    ax0.set_xlim(0.5, K + 0.5)
    ax0.set_ylim(0, 1.05)
    ax0.tick_params(labelsize=11)
    ax0.grid(axis="y", alpha=0.3)

    pct = 100.0 * n_match / K
    ax1.hist(pct, bins=(np.arange(0, K + 2) - 0.5) * (100.0 / K), weights=np.full(len(pct), 1.0 / len(pct)),
             edgecolor="black", color="#d62728", alpha=0.85)
    ax1.set_xlabel(r"% of orders that recover the true mode", fontsize=12)
    ax1.set_ylabel("fraction of prompts", fontsize=12)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_xlim(-100.0 / (2 * K), 100 + 100.0 / (2 * K))
    ax1.tick_params(labelsize=11)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_training_curve(train: dict, path: Path) -> None:
    """App. "Training curves", PCFG panel: validation NELBO (nats/seq), an estimate of -mu~."""
    r, c = train["result"], train["config"]
    epochs, val = [h["epoch"] for h in r["history"]], [h["val_loss"] for h in r["history"]]
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    ax.plot(epochs, val, "o-", color="#ff7f0e", markersize=3)
    ax.axvline(r["best_epoch"], ls="--", color="gray", alpha=0.6)
    ax.annotate(f"best val ({r['best_val_loss']:.1f})\n@ ep {r['best_epoch']}", (r["best_epoch"], max(val)),
                xytext=(8, -30), textcoords="offset points", fontsize=9, color="gray")
    ax.set_xlabel("epoch")
    ax.set_ylabel("val. NELBO (nats/seq)")
    n_tokens = sum(len(ids) for ids in pcfg.SLOT_IDS.values())                   # grammar tokens; PAD and MASK excluded
    ax.set_title(f"PCFG MDM (T={T}, |V|={n_tokens}, {r['param_count'] / 1e3:.0f}K params, {c['epochs']} epochs)",
                 fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _diff_str(d: dict) -> str:
    return f"{d['mean']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]"


def search_errors(b48: dict, b96: dict) -> dict:
    """Per (prompt, order) pair: does the beam-48 argmax change at beam 96, and by how much does its
    beam score (log p_sigma of the decoded positions given the prompt) rise?"""
    assert b48["result"]["prompts"] == b96["result"]["prompts"] and b48["result"]["orders"] == b96["result"]["orders"]
    m48, m96 = np.array(b48["result"]["modes"]), np.array(b96["result"]["modes"])          # (P, K, T)
    changed = (m48 != m96).any(axis=-1)                                                    # (P, K)
    gain = (np.array(b96["result"]["beam_scores"]) - np.array(b48["result"]["beam_scores"]))[changed]
    return {"n_pairs": int(changed.size), "n_changed": int(changed.sum()), "frac_changed": float(changed.mean()),
            "n_higher": int((gain > 0).sum()), "min_gain": float(gain.min()), "median_gain": float(np.median(gain))}


def cmd_report(args):
    setup(0)  # no randomness here; configures logging and determinism like every entry point
    s = PAPER_SEEDS
    pool48, pool96 = pool_name(48, s["prompts"], s["orders"]), pool_name(96, s["prompts"], s["orders"])
    names = {"train": train_name(s["train"], s["data"]), "b48": pool48, "b96": pool96,
             "rerank": rerank_name(pool48, s["rerank"]), "eps": epsilon_name(pool48, s["epsilon"]),
             "fit": fit_name(s["fit"], s["data"])}
    R = {k: load_result(OUT / f"{v}.json") for k, v in names.items()}
    src = {k: f"`{v}.json`" for k, v in names.items()}
    tr, p48, p96 = R["train"]["result"], R["b48"]["result"]["summary"], R["b96"]["result"]["summary"]
    tab, eps, err = R["rerank"]["result"]["table"], R["eps"]["result"]["summary"], search_errors(R["b48"], R["b96"])
    first_val = tr["history"][0]["val_loss"]

    def row(*cells):
        return "| " + " | ".join(str(c) for c in cells) + " |"

    L = ["# PCFG results", "", "Generated by `python -m experiments.pcfg report` from the JSON files in this directory.",
         "All files are in `results/pcfg/`.", "",
         "## Model and training (App. \"PCFG MDM training\", \"Training curves\")", "",
         row("quantity", "value", "source"), row("---", "---", "---"),
         row("parameters", f"{tr['param_count']:,}", src["train"]),
         row("selected epoch (lowest val loss, of %d)" % R["train"]["config"]["epochs"], tr["best_epoch"], src["train"]),
         row("val loss at selected epoch (NELBO, nats/seq)", f"{tr['best_val_loss']:.2f}", src["train"]),
         row("val loss at epoch 1", f"{first_val:.1f}", src["train"]), "",
         "## Model fit: order-averaged model NLL vs exact data NLL (nats/seq)", "",
         f"Model NLL is -mu^_M(x) with M = {FIT_ORDERS} i.i.d. orders per sequence; gap = E_x[log p(x) - mu^_M(x)] "
         "(estimates E_sigma KL(p_data || p_sigma)), +- SE over sequences.", "",
         row("split", "n", "true NLL", "model NLL", "gap", "gap per token", "source"), row(*["---"] * 7)]
    for k in ("val", "test"):
        f = R["fit"]["result"][k]
        L.append(row(k, f["n"], f"{f['true_nll']:.2f}", f"{f['model_nll']:.2f} +- {f['model_nll_se']:.2f}",
                     f"{f['gap']:.3f} +- {f['gap_se']:.3f}", f"{f['gap_per_token']:.4f}", src["fit"]))
    L += ["", "## Phenomenon (Sec. 3.2, Fig. 1) and beam-width sensitivity (App.)", "",
          row("statistic", "beam 48 (Fig. 1)", "beam 96", "source"), row(*["---"] * 4)]
    for key, label, fmt in [("n_ge2_distinct", "prompts with >= 2 distinct argmaxes (of %d)" % p48["n_prompts"], "{}"),
                            ("frac_ge2_distinct", "fraction with >= 2 distinct argmaxes", "{:.3f}"),
                            ("mean_distinct", "mean # distinct argmaxes per prompt", "{:.2f}"),
                            ("median_distinct", "median # distinct argmaxes", "{:.0f}"),
                            ("n_all_distinct", f"prompts with {N_ORDERS}/{N_ORDERS} distinct argmaxes", "{}"),
                            ("frac_all_agree", "fraction on which all orders agree", "{:.3f}"),
                            ("mean_match", "mean # orders that recover the data mode", "{:.2f}"),
                            ("frac_no_match", "fraction where no order finds the data mode", "{:.3f}"),
                            ("frac_all_match", "fraction where every order finds it", "{:.3f}"),
                            ("oracle", "fraction whose pool contains the data mode (oracle)", "{:.3f}"),
                            ("n_data_mode_certified", "data mode certified exact by branch-and-bound", "{}")]:
        L.append(row(label, fmt.format(p48[key]), fmt.format(p96[key]), f"{src['b48']}, {src['b96']}"))
    L += ["", f"Search errors: {err['n_changed']}/{err['n_pairs']} ({err['frac_changed']:.1%}) of the beam-48 per-order "
          f"argmaxes change at beam 96; {err['n_higher']}/{err['n_changed']} of the changed ones score strictly higher "
          f"under their order (min gain {err['min_gain']:.3g}, median {err['median_gain']:.3g} nats). "
          f"Source: {src['b48']}, {src['b96']}.", "",
          "Data mode: for each prompt, the best of the 16 per-topic modes (every free position at its slot's argmax "
          "under topic z) ranked by the full mixture likelihood p(x); branch-and-bound over all completions then "
          "certifies that no completion has higher p(x | prompt) (by more than 1e-9 nats).", "",
          "## Table 1: data-mode hit rate (Sec. 5.1)", "",
          "Baseline: per-order argmax, averaged over the 16 orders, +- bootstrap SE over orders (%d resamples). "
          "OMS rows: mean over %d scoring-order seeds %s, +- std (ddof=1) as in the caption; SE = std/sqrt(%d). "
          "Relative gap = (oracle - hit)/oracle. Paired differences: per-prompt hit averaged over seeds, "
          "95%% percentile bootstrap CI over the %d prompts." % (N_BOOT, len(R["rerank"]["config"]["seeds"]),
                                                                R["rerank"]["config"]["seeds"],
                                                                len(R["rerank"]["config"]["seeds"]), p48["n_prompts"]), "",
          row("method", "hit rate", "SE", "relative gap to oracle", "minus M=1 [95% CI]", "minus baseline [95% CI]", "source"),
          row(*["---"] * 7),
          row("per-order argmax (baseline)", f"{tab['baseline']['mean']:.3f} +- {tab['baseline']['se_over_orders']:.3f}",
              f"{tab['baseline']['se_over_orders']:.4f} (orders), {tab['baseline']['se_over_prompts']:.4f} (prompts)",
              f"{tab['baseline']['rel_gap']:.1%}", "", "", src["rerank"])]
    for M in RERANK_MS:
        t = tab[f"M{M}"]
        L.append(row(f"OMS-rerank, M={M}", f"{t['mean']:.3f} +- {t['std']:.3f}", f"{t['se']:.4f}", f"{t['rel_gap']:.1%}",
                     _diff_str(t["minus_M1"]) if M > 1 else "", _diff_str(t["minus_baseline"]), src["rerank"]))
    ps = R["rerank"]["result"]["per_sigma"]
    L += [row("oracle (data mode in pool)", f"{tab['oracle']:.3f}", "", "0%", "", "", src["rerank"]), "",
          f"Single orders as decoders: L2R {ps['l2r']:.3f}, reverse {ps['reverse']:.3f}, range over the 16 orders "
          f"[{ps['min']:.3f}, {ps['max']:.3f}]. Source: {src['rerank']}.", "",
          "## Order disagreement eps and pool gap Delta (not in the paper)", "",
          f"Per prompt, the pool is its distinct beam-48 argmaxes plus the data mode, scored under the same "
          f"S = {EPS_ORDERS} i.i.d. orders. Statistics over the {eps['n_multi']} of {eps['n_prompts']} prompts whose "
          f"pool has >= 2 candidates. mu^ is the mean over the S orders (the reference mu~). Both eps^ use only the "
          f"S sampled orders and grow with S. The half-range is a guaranteed lower bound on "
          f"eps(x) = sup_sigma abs(log p_sigma(x) - mu~(x)); the max deviation from mu^ is the plug-in of that "
          f"definition (not guaranteed <= eps(x), since mu^ != mu~). "
          f"Delta_top = best - second-best mu^; its SE is paired over the shared orders. M_pred = Prop. 3's "
          f"8 eps^2/Delta^2 log(2|C|/delta) at eps = pool max half-range, delta = {EPS_DELTA}. "
          f"Source: {src['eps']}.", "",
          row("quantity (nats unless noted)", "mean", "median", "p10", "p90", "max"), row(*["---"] * 6)]
    for key, label in [("eps_half_range_max", "eps^ (half-range, max over pool)"),
                       ("eps_max_dev_max", "eps^ (max abs(log p_sigma - mu^), max over pool)"),
                       ("std_sigma_mean", "Std over orders of log p_sigma (mean over pool)"),
                       ("eps_over_absmu", "eps^ half-range / abs(mu^) (mean over pool)"),
                       ("delta_closest", "Delta closest pair (Prop. 3)"), ("delta_top", "Delta_top"),
                       ("delta_top_se", "paired SE of Delta_top"), ("M_pred_closest", "M_pred with Delta closest"),
                       ("M_pred_top", "M_pred with Delta_top"),
                       ("log10_M_pred_top_over_M_emp", "log10(M_pred_top / M_emp), prompts reaching 95%")]:
        d = eps[key]
        L.append(row(label, *[f"{d[s_]:.4g}" for s_ in ("mean", "median", "p10", "p90", "max")]))
    m_max = R["eps"]["config"]["Ms"][-1]

    def fmt_m(v):
        return f"> {m_max} (not reached)" if v is None else f"{v:.0f}"

    L += ["", f"Delta_top < 2 SE on {eps['frac_delta_top_below_2se']:.1%} of prompts.", "",
          f"Empirical M (smallest M in {R['eps']['config']['Ms']} whose M-order estimate picks the mu^ winner in "
          f">= {1 - EPS_DELTA:.0%} of {R['eps']['config']['n_resample']} resamples): reached by "
          f"{eps['M_emp_n_reached']}/{eps['n_multi']} prompts. Over all {eps['n_multi']} prompts (non-reaching "
          f"ones count as M > {m_max}): median {fmt_m(eps['M_emp_median_all'])}, p90 {fmt_m(eps['M_emp_p90_all'])}. "
          f"Over reaching prompts only: "
          f"median {eps['M_emp_median_reached']:.0f}, p90 {eps['M_emp_p90_reached']:.0f}.", "",
          row("M", *R["eps"]["config"]["Ms"]), row(*["---"] * (len(R["eps"]["config"]["Ms"]) + 1)),
          row("mean top-1 agreement with the mu^ winner", *[f"{a:.3f}" for a in eps["agreement_by_M"]]), ""]
    (OUT / "tables.md").write_text("\n".join(L))
    log.info("wrote %s", OUT / "tables.md")
    ph = R["b48"]["result"]
    plot_phenomenon(np.array(ph["n_distinct"]), np.array(ph["n_match"]), N_ORDERS, FIG / "pcfg_phenomenon.png")
    plot_training_curve(R["train"], FIG / "pcfg_training_curve.png")
    log.info("wrote %s, %s", FIG / "pcfg_phenomenon.png", FIG / "pcfg_training_curve.png")


# ----------------------------------------------------------------------------- CLI

def main():
    p = argparse.ArgumentParser(description="PCFG experiments (Sec. 3.2, 5.1 and appendix).")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_, model=True):
        s = sub.add_parser(name, help=help_)
        s.set_defaults(fn=fn)
        if model:
            s.add_argument("--checkpoint", default=str(CHECKPOINT_DIR / "mdm_hard.pt"))
            s.add_argument("--overwrite", action="store_true", help="replace existing outputs")
        return s

    s = add("train", cmd_train, "train the MDM (writes --checkpoint)")
    s.add_argument("--seed", type=int, default=PAPER_SEEDS["train"], help="init, shuffling and masking")
    s.add_argument("--data_seed", type=int, default=PAPER_SEEDS["data"])
    s.add_argument("--epochs", type=int, default=TRAIN_HP["epochs"])
    s = add("phenomenon", cmd_phenomenon, "per-order beam-search argmaxes and data modes")
    s.add_argument("--beam_width", type=int, default=48)
    s.add_argument("--prompt_seed", type=int, default=PAPER_SEEDS["prompts"])
    s.add_argument("--order_seed", type=int, default=PAPER_SEEDS["orders"], help="the 14 random orders")
    s.add_argument("--data_seed", type=int, default=PAPER_SEEDS["data"])
    default_pool = pool_name(48, PAPER_SEEDS["prompts"], PAPER_SEEDS["orders"])
    s = add("rerank", cmd_rerank, "Table 1: OMS-rerank of the per-order argmax pools")
    s.add_argument("--pool", default=default_pool, help="phenomenon result in results/pcfg (file stem)")
    s.add_argument("--seeds", type=int, nargs="+", default=list(PAPER_SEEDS["rerank"]), help="scoring orders")
    s = add("epsilon", cmd_epsilon, "eps, Delta and empirical M on the candidate pools")
    s.add_argument("--pool", default=default_pool, help="phenomenon result in results/pcfg (file stem)")
    s.add_argument("--seed", type=int, default=PAPER_SEEDS["epsilon"], help="scoring orders and M_emp resampling")
    s = add("fit", cmd_fit, "order-averaged model NLL vs exact NLL on val and test")
    s.add_argument("--seed", type=int, default=PAPER_SEEDS["fit"], help="scoring orders")
    s.add_argument("--data_seed", type=int, default=PAPER_SEEDS["data"])
    add("report", cmd_report, "tables.md and figures from results/pcfg", model=False)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
