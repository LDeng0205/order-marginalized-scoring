"""Sudoku experiments (paper Sec. 5.2, App. C, E): train the MDM, evaluate decoders, measure eps, report.

    train     the 805,120-parameter Sudoku MDM -> checkpoints/mdm_sudoku.pt and its training curve (App. E)
    eval      one decoder on n unique-solution puzzles per hint level -> one results/sudoku/<cell>.json per cell
                --method top_prob | top_prob_margin   single-order greedy baselines (Table 2)
                --method l2r --B 1 | 16               L2R greedy / L2R beam-16 (Table 2 reports beam-16)
                --method beam --B 1024 | 2560         beam search over the per-beam top-prob order (compute matched)
                --method oms --N --M ...              OMS-bon (Algorithm 2); --M 1 is best-of-N with single-order
                                                      scoring. Several --M values score the same pools. The
                                                      --proposal random, --select argmax_log_w and --tau runs
                                                      are the App. C ablations.
    epsilon   per-order log-likelihoods of OMS-bon candidate pools -> eps_hat, Delta_top, M_emp (eps/Delta table)
    time      wall-clock seconds per puzzle of top-prob and OMS-bon, one puzzle at a time (App. C timing table);
              run it alone on an otherwise idle GPU
    report    results/sudoku/tables.md (every Sudoku number with its source file, and a check of every
              qualitative Sudoku claim of the paper) and
              results/figures/sudoku_training_curve.png

Seeds (each is recorded in the result config; defaults are the values behind the paper's numbers):
    train --seed            setup(seed): model initialisation, masking (t and masks), batch shuffling
    train --data_seed       training grids np.random.default_rng(data_seed), validation grids data_seed + 1
    train --val_bank_seed   fixed validation (t, mask) bank: CPU generators seeded val_bank_seed and + 1
    --gen_seed              puzzles: a fresh np.random.default_rng(gen_seed) per hint level
    eval/epsilon --seed     setup(seed); OMS-bon re-seeds torch with it at every puzzle (token sampling,
                            scoring orders) and the random-order proposal uses
                            np.random.RandomState(seed). epsilon also draws its S reference orders right
                            after setup(seed) and bootstraps M_emp with np.random.default_rng(seed).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from oms.models import MDMTransformerV2, TransformerConfig, param_count
from oms.orders import log_p_sigma_batch, mdm_map_fixed_order_beam_bulk, random_orders
from oms.stats import mcnemar_exact
from oms.sudoku import (T, VOCAB_SIZE, ForwardCounter, adaptive_beam_search, generate_puzzles, greedy_decode,
                        is_exact_match, oms_bon_decode, pool_stats, train)
from oms.utils import CHECKPOINT_DIR, DEVICE, REPO_ROOT, RESULTS_DIR, load_result, save_result, setup

log = logging.getLogger("sudoku")
OUT_DIR = RESULTS_DIR / "sudoku"
FIG_DIR = RESULTS_DIR / "figures"
HINTS = [25, 28, 31]


# ---------------------------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------------------------

def weights_sha256(state_dict: dict) -> str:
    """Path-independent fingerprint of a state dict (tensor bytes in key order)."""
    h = hashlib.sha256()
    for k in sorted(state_dict):
        h.update(k.encode())
        h.update(state_dict[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def repo_relative(path) -> str:
    """`path` relative to the repository root when inside it, so result configs are machine independent."""
    p = Path(path).resolve()
    return str(p.relative_to(REPO_ROOT)) if p.is_relative_to(REPO_ROOT) else str(p)


def load_model(path: Path) -> tuple[ForwardCounter, str]:
    """The eval-mode checkpoint model wrapped in a ForwardCounter, and its weights_sha256."""
    ckpt = torch.load(path, weights_only=True, map_location=DEVICE)
    model = MDMTransformerV2(TransformerConfig(**ckpt["cfg"]), dropout=0.0).to(DEVICE)
    model.load_state_dict(ckpt["model"])
    return ForwardCounter(model.eval()), weights_sha256(ckpt["model"])


def load_puzzles(n_hints: int, n: int, gen_seed: int, cache_dir: Path):
    """generate_puzzles with a JSON cache (results/sudoku/cache/), since generation takes ~10-30 s."""
    path = cache_dir / f"puzzles_h{n_hints}_n{n}_gen{gen_seed}.json"
    if path.exists():
        d = json.loads(path.read_text())
        return [{int(k): v for k, v in p.items()} for p in d["prompts"]], [np.array(s, np.int8) for s in d["solutions"]]
    prompts, solutions = generate_puzzles(n, n_hints, np.random.default_rng(gen_seed))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"prompts": prompts, "solutions": [s.tolist() for s in solutions]}))
    return prompts, solutions


def summarize(n_hints: int, correct: list[bool], **per_puzzle) -> dict:
    """Accuracy with binomial SE sqrt(p(1-p)/n), means of the per-puzzle stats, and the raw lists."""
    p, n = float(np.mean(correct)), len(correct)
    out = {"hint": n_hints, "n": n, "accuracy": p, "se": float(np.sqrt(p * (1 - p) / n))}
    out.update({f"{k}_mean": float(np.mean(v)) for k, v in per_puzzle.items()})
    out["per_puzzle"] = {"correct": [int(c) for c in correct], **per_puzzle}
    return out


def cell_name(a, M: int | None = None) -> str:
    hints = f"h{'-'.join(map(str, a.hints))}_n{a.n}"
    if a.method == "oms":
        return (f"oms_N{a.N}_M{M}_tau{a.tau:g}_{a.proposal}_{a.select}_{hints}"
                f"_seed{a.seed}_gen{a.gen_seed}.json")
    width = {"l2r": f"_B{a.B}", "beam": f"_top_prob_B{a.B}"}.get(a.method, "")
    return f"{a.method}{width}_{hints}_gen{a.gen_seed}.json"


# ---------------------------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------------------------

def cmd_train(a) -> None:
    setup(a.seed)
    cfg = TransformerConfig(vocab_size=VOCAB_SIZE, seq_len=T, d_model=a.d_model, n_heads=a.n_heads,
                            n_layers=a.n_layers, d_ff=a.d_ff, dropout=a.dropout)
    config = {k: v for k, v in vars(a).items() if k not in ("func", "overwrite", "out_dir", "ckpt")} | {"loss": "NELBO (weight 1/t)"}
    out = Path(a.out_dir) / f"train_seed{a.seed}_data{a.data_seed}_bank{a.val_bank_seed}.json"
    ckpt = Path(a.ckpt)
    for p in (out, ckpt):
        if p.exists() and not a.overwrite:
            raise FileExistsError(f"{p} exists; pass --overwrite to replace it")
    t0 = time.time()
    model, result, epoch_s = train(cfg, a.n_train, a.n_val, a.epochs, a.batch_size, a.lr, a.data_seed,
                                   a.val_bank_seed, DEVICE)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "cfg": dataclasses.asdict(cfg), "args": config}, ckpt)
    result.update(param_count=param_count(model), weights_sha256=weights_sha256(model.state_dict()))
    save_result(out, result, config, timing={"train_s": time.time() - t0, "epoch_end_s": epoch_s},
                overwrite=a.overwrite)
    log.info("saved %s (%d params, final val %.4f)", ckpt, result["param_count"], result["history"][-1]["val_loss"])


# ---------------------------------------------------------------------------------------------
# eval
# ---------------------------------------------------------------------------------------------

def eval_hint(a, model: ForwardCounter, prompts, solutions) -> dict[int | None, dict]:
    """Run the decoder of `a` on one hint level; returns {M or None: summary}."""
    h, n = len(prompts[0]), len(prompts)
    model.n_rows = 0
    if a.method in ("top_prob", "top_prob_margin"):
        decoded = greedy_decode(model, prompts, margin=a.method == "top_prob_margin")
    elif a.method == "l2r":
        decoded, _, _ = mdm_map_fixed_order_beam_bulk(model, [list(range(T))] * n, T, prompts, beam_width=a.B)
    if a.method in ("top_prob", "top_prob_margin", "l2r"):   # batched over puzzles: report the mean cost
        s = summarize(h, [is_exact_match(d, sol) for d, sol in zip(decoded, solutions)])
        return {None: {**s, "fwd_mean": model.n_rows / n}}
    if a.method == "beam":
        correct, fwd = [], []
        for prompt, sol in zip(prompts, solutions):
            start = model.n_rows
            correct.append(is_exact_match(adaptive_beam_search(model, prompt, a.B), sol))
            fwd.append(model.n_rows - start)
        return {None: summarize(h, correct, fwd=fwd)}
    rows = {M: {"correct": [], "fwd": []} for M in a.M}
    U = []
    for k, (prompt, sol) in enumerate(zip(prompts, solutions)):
        out = oms_bon_decode(model, prompt, a.N, a.M, a.tau, a.seed, a.proposal, a.select)
        U.append(len(out["pool"]))
        for M in a.M:
            rows[M]["correct"].append(is_exact_match(out["choice"][M], sol))
            rows[M]["fwd"].append(out["rollout_passes"] + out["score_passes"][M])
        if (k + 1) % 50 == 0:
            log.info("  hint %d [%d/%d] mean U %.1f", h, k + 1, n, np.mean(U))
    res = {}
    for M in a.M:
        scored = [u > 1 and a.select == "mu_rerank" for u in U]
        formula = [a.N * (T - h) + (u * M * T if s else 0) for u, s in zip(U, scored)]
        res[M] = summarize(h, rows[M]["correct"], fwd=rows[M]["fwd"], U=U)
        res[M]["fwd_formula_mean"] = float(np.mean(formula))
    return res


def cmd_eval(a) -> None:
    setup(a.seed)
    model, sha = load_model(Path(a.ckpt))
    Ms = a.M if a.method == "oms" else [None]
    outs = {M: Path(a.out_dir) / cell_name(a, M) for M in Ms}
    for p in outs.values():
        if p.exists() and not a.overwrite:
            raise FileExistsError(f"{p} exists; pass --overwrite to replace it")
    keys = ["method", "hints", "n", "gen_seed", "seed"] + {"l2r": ["B"], "beam": ["B"], "oms": [
        "N", "tau", "proposal", "select"]}.get(a.method, [])
    results, timing = {M: {} for M in Ms}, {}
    for h in a.hints:
        prompts, solutions = load_puzzles(h, a.n, a.gen_seed, Path(a.out_dir) / "cache")
        t0 = time.time()
        for M, r in eval_hint(a, model, prompts, solutions).items():
            results[M][str(h)] = r
            log.info("%s hint %d: acc %.3f, fwd/puzzle %.0f", outs[M].name, h, r["accuracy"], r["fwd_mean"])
        timing[str(h)] = time.time() - t0
    for M, path in outs.items():
        config = {k: getattr(a, k) for k in keys} | ({"M": M} if M else {}) | {"ckpt": repo_relative(a.ckpt), "weights_sha256": sha}
        save_result(path, results[M], config, timing={"wall_clock_s_per_hint": timing}, overwrite=a.overwrite)


# ---------------------------------------------------------------------------------------------
# time (App. C timing table)
# ---------------------------------------------------------------------------------------------

def cmd_time(a) -> None:
    """Seconds per puzzle of top-prob (greedy) and OMS-bon (N, M), each puzzle decoded on its own.

    Both decoders see one puzzle at a time (OMS-bon batches its N rollouts), so the times compare
    latency per puzzle. Each hint level starts with an untimed warm-up call of both decoders; neither
    call changes the results, since greedy decoding uses no randomness and OMS-bon re-seeds per puzzle.
    Accuracies go in `result` (they must match the eval cells); the times go in `timing`.
    """
    setup(a.seed)
    model, sha = load_model(Path(a.ckpt))
    path = Path(a.out_dir) / (f"timing_N{a.N}_M{a.M}_tau{a.tau:g}_h{'-'.join(map(str, a.hints))}_n{a.n}"
                              f"_seed{a.seed}_gen{a.gen_seed}.json")
    if path.exists() and not a.overwrite:
        raise FileExistsError(f"{path} exists; pass --overwrite to replace it")
    decoders = {"top_prob": lambda p: greedy_decode(model, [p], margin=False)[0],
                "oms": lambda p: oms_bon_decode(model, p, a.N, [a.M], a.tau, a.seed)["choice"][a.M]}

    def clock(fn, p) -> tuple[list[int], float]:
        torch.cuda.synchronize(); t0 = time.perf_counter()
        out = fn(p)
        torch.cuda.synchronize()
        return out, time.perf_counter() - t0

    result, timing = {}, {}
    for h in a.hints:
        prompts, solutions = load_puzzles(h, a.n, a.gen_seed, Path(a.out_dir) / "cache")
        result[str(h)], timing[str(h)] = {}, {}
        for name, fn in decoders.items():
            clock(fn, prompts[0])                                                   # warm-up, untimed
            runs = [clock(fn, p) for p in prompts]
            result[str(h)][name] = summarize(h, [is_exact_match(d, s) for (d, _), s in zip(runs, solutions)])
            timing[str(h)][name] = [t for _, t in runs]
            log.info("hint %d %s: acc %.3f, %.4f s/puzzle", h, name, result[str(h)][name]["accuracy"],
                     np.mean(timing[str(h)][name]))
    power = subprocess.run(["nvidia-smi", "--query-gpu=power.limit", "--format=csv,noheader"],
                           capture_output=True, text=True).stdout.strip()
    config = {"hints": a.hints, "n": a.n, "gen_seed": a.gen_seed, "seed": a.seed, "N": a.N, "M": a.M, "tau": a.tau,
              "ckpt": repo_relative(a.ckpt), "weights_sha256": sha}
    save_result(path, result, config, timing={"s_per_puzzle": timing, "gpu_power_limit": power},
                overwrite=a.overwrite)


# ---------------------------------------------------------------------------------------------
# epsilon
# ---------------------------------------------------------------------------------------------

def cmd_epsilon(a) -> None:
    setup(a.seed)
    model, sha = load_model(Path(a.ckpt))
    prompts, solutions = load_puzzles(a.hint, a.n, a.gen_seed, Path(a.out_dir) / "cache")
    orders = random_orders(a.S, T, DEVICE)                                          # (S, T), shared by all pools
    rng = np.random.default_rng(a.seed)
    name = f"epsilon_h{a.hint}_n{a.n}_N{a.N}_tau{a.tau:g}_S{a.S}_seed{a.seed}_gen{a.gen_seed}"
    out, npz = Path(a.out_dir) / f"{name}.json", Path(a.out_dir) / f"{name}.npz"
    if (out.exists() or npz.exists()) and not a.overwrite:
        raise FileExistsError(f"{out} exists; pass --overwrite to replace it")
    rows, arrays = [], {}
    for i, (prompt, sol) in enumerate(zip(prompts, solutions)):
        pool = oms_bon_decode(model, prompt, a.N, [], a.tau, a.seed)["pool"]
        if len(pool) < 2:
            rows.append({"puzzle": i, "pool_size": len(pool), "skipped": True})
            continue
        C = len(pool)
        xs = torch.tensor(pool, device=DEVICE).repeat_interleave(a.S, dim=0)       # (C * S, T)
        sg = orders.repeat(C, 1)                                                     # (C * S, T)
        lp = torch.cat([log_p_sigma_batch(model, xs[s:s + 8192], sg[s:s + 8192])
                        for s in range(0, C * a.S, 8192)]).view(C, a.S).cpu().numpy()  # (C, S) float32
        correct = np.array([is_exact_match(c, sol) for c in pool])
        st = pool_stats(lp.astype(np.float64), a.delta, rng)
        rows.append({"puzzle": i, "skipped": False, **st, "solution_in_pool": bool(correct.any()),
                     "mu_winner_correct": bool(correct[st.pop("winner")])})
        arrays[f"lp_{i}"], arrays[f"correct_{i}"] = lp, correct
    multi = [r for r in rows if not r["skipped"]]
    Ms = list(multi[0]["agreement_by_M"])
    M_emp = np.array([r["M_emp"] if r["M_emp"] is not None else np.inf for r in multi])
    med = lambda k: float(np.median([r[k] for r in multi]))
    summary = {
        "n_puzzles": len(rows), "n_pools_ge2": len(multi), "S": a.S, "delta": a.delta,
        "eps_hat_max_median": med("eps_hat_max"), "eps_over_absmu_mean": float(np.mean([r["eps_over_absmu"] for r in multi])),
        "std_sigma_mean": float(np.mean([r["std_sigma_mean"] for r in multi])),
        "delta_min_median": med("delta_min"), "delta_top_median": med("delta_top"),
        "delta_top_paired_se_median": med("delta_top_paired_se"),
        "frac_delta_top_gt_2se": float(np.mean([r["delta_top"] > 2 * r["delta_top_paired_se"] for r in multi])),
        "M_pred_delta_min_median": med("M_pred_delta_min"), "M_pred_delta_top_median": med("M_pred_delta_top"),
        "M_emp_median": float(np.median(M_emp)), "M_emp_n_not_reached": int(np.isinf(M_emp).sum()), "M_max_tried": Ms[-1],
        "agreement_by_M": {M: float(np.mean([r["agreement_by_M"][M] for r in multi])) for M in Ms},
        "solution_in_pool": float(np.mean([r["solution_in_pool"] for r in multi])),
        "mu_winner_correct": float(np.mean([r["mu_winner_correct"] for r in multi])),
    }
    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz, **arrays)
    lp_sha = hashlib.sha256(b"".join(arrays[k].tobytes() for k in sorted(arrays))).hexdigest()
    config = {k: getattr(a, k) for k in ("hint", "n", "N", "tau", "S", "delta", "seed", "gen_seed")}
    save_result(out, {"summary": summary, "per_puzzle": rows, "npz": npz.name, "npz_sha256": lp_sha},
                config | {"ckpt": repo_relative(a.ckpt), "weights_sha256": sha}, overwrite=a.overwrite)


# ---------------------------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------------------------

MAIN = dict(hints=HINTS, n=150, gen_seed=42)
H28 = dict(hints=[28], n=100, gen_seed=42)
OMS = dict(method="oms", tau=0.7, proposal="top_prob", select="mu_rerank")
SEEDS = [11, 12, 13]


class Cells:
    """Index of the eval results in a directory, looked up by config."""

    def __init__(self, out_dir: Path):
        self.items = [(p.name, d["config"], d["result"]) for p in sorted(out_dir.glob("*.json"))
                      for d in [load_result(p)] if "method" in d["config"]]

    def get(self, **cond):
        hits = [(f, r) for f, c, r in self.items if all(c.get(k) == v for k, v in cond.items())]
        assert len(hits) <= 1, f"ambiguous {cond}: {[f for f, _ in hits]}"
        return hits[0] if hits else (None, None)


def _acc(r, h) -> str:
    return f"{r[str(h)]['accuracy']:.3f} ± {r[str(h)]['se']:.3f}" if r and str(h) in r else "n/a"


def _per_hint(r, key: str, fmt: str = ",.0f", hints=HINTS) -> str:
    """'a / b / c' of r[h][key] over hints, '' if absent."""
    return " / ".join(format(r[str(h)][key], fmt) for h in hints) if r and key in r[str(hints[0])] else ""


def _mcnemar(ra, rb, h) -> str:
    if not (ra and rb):
        return "n/a"
    t = mcnemar_exact(ra[str(h)]["per_puzzle"]["correct"], rb[str(h)]["per_puzzle"]["correct"])
    return f"+{t['only_a']}/−{t['only_b']}, p={t['p_two_sided']:.2g}"


def _src(f) -> str:
    return f"`{f}`" if f else "missing"


def _table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
           ["| " + " | ".join(map(str, r)) + " |" for r in rows] + [""]


def main_rows(seed: int = 11) -> list[tuple[str, dict]]:
    """(label, config lookup) for the rows of the compute-matched main table (Table 2)."""
    o = dict(**MAIN, **OMS, seed=seed)
    return [("top-prob", dict(**MAIN, method="top_prob")), ("top-prob-margin", dict(**MAIN, method="top_prob_margin")),
            ("L2R greedy", dict(**MAIN, method="l2r", B=1)), ("L2R beam-16", dict(**MAIN, method="l2r", B=16)),
            ("best-of-N, single order (M=1), N=1024", dict(o, N=1024, M=1)),
            ("best-of-N, single order (M=1), N=2560", dict(o, N=2560, M=1)),
            ("beam over top-prob order, B=1024", dict(**MAIN, method="beam", B=1024)),
            ("beam over top-prob order, B=2560", dict(**MAIN, method="beam", B=2560)),
            ("OMS-bon N=128, M=4", dict(o, N=128, M=4)), ("OMS-bon N=512, M=4", dict(o, N=512, M=4)),
            ("OMS-bon N=512, M=16", dict(o, N=512, M=16))]


def main_section(cells: Cells) -> list[str]:
    md = ["## Compute-matched main table (Table 2), n=150", ""]
    rows = []
    for label, cond in main_rows():
        f, r = cells.get(**cond)
        rows.append([label] + [_acc(r, h) for h in HINTS] + [_per_hint(r, "fwd_mean"), _per_hint(r, "fwd_formula_mean"),
                     _per_hint(r, "U_mean", ".1f"), _src(f)])
    md += _table(["method", "h=25", "h=28", "h=31", "fwd/puzzle h25/28/31", "formula", "U", "source"], rows)
    _, top = cells.get(**MAIN, method="top_prob")
    o = dict(**MAIN, **OMS, seed=11)
    _, oms = cells.get(**o, N=512, M=4)
    ratios = [N / r[str(h)]["U_mean"] for N in (128, 512, 1024) for r in [cells.get(**o, N=N, M=4)[1]] if r
              for h in HINTS]
    if top and oms:
        md += ["Forward passes of OMS-bon N=512, M=4 relative to top-prob (h25/28/31): " + " / ".join(
            f"{oms[str(h)]['fwd_mean'] / top[str(h)]['fwd_mean']:,.0f}×" for h in HINTS) + "."]
    if ratios:
        md += [f"N/U over the OMS-bon cells N ∈ {{128, 512, 1024}}: {min(ratios):.1f}–{max(ratios):.1f}."]
    md += ["", f"Paired exact two-sided McNemar, OMS-bon N=512 M=4 vs each row (+only OMS correct / −only row correct):", ""]
    md += _table(["row", "h=25", "h=28", "h=31"], [[label] + [_mcnemar(oms, cells.get(**c)[1], h) for h in HINTS]
                                                   for label, c in main_rows() if (c.get("N"), c.get("M")) != (512, 4)])
    md += ["M=4 vs M=1 scoring of identical candidate pools (n=150):", ""]
    md += _table(["N", "h=25", "h=28", "h=31", "source (M=4; M=1 file differs only in M)"], [
        [N] + [_mcnemar(cells.get(**o, N=N, M=4)[1], cells.get(**o, N=N, M=1)[1], h) for h in HINTS]
        + [_src(cells.get(**o, N=N, M=4)[0])] for N in (128, 512, 1024)])
    return md


def seed_section(cells: Cells) -> list[str]:
    md = [f"## Seed replication (eval seeds {SEEDS}), n=150: mean ± sd over seeds (per-seed values)", ""]
    rows = []
    for N, M in ((1024, 1), (128, 4), (512, 4)):
        rs = [cells.get(**MAIN, **OMS, seed=s, N=N, M=M) for s in SEEDS]
        if not all(r for _, r in rs):
            rows.append([f"N={N}, M={M}", "n/a", "n/a", "n/a", ""])
            continue
        acc = np.array([[r[str(h)]["accuracy"] for h in HINTS] for _, r in rs])       # (seeds, hints)
        rows.append([f"N={N}, M={M}"] + [f"{c.mean():.3f} ± {c.std(ddof=1):.3f} ({', '.join(f'{v:.3f}' for v in c)})"
                                          for c in acc.T] + [", ".join(_src(f) for f, _ in rs)])
    return md + _table(["cell", "h=25", "h=28", "h=31", "sources"], rows)


def scaling_section(cells: Cells) -> list[str]:
    md = ["## App. C compute scaling, hint 28, n=100", ""]
    rows = []
    for N in (32, 64, 128, 256, 512, 1024):
        (f4, r4), (_, r1), (_, r16) = (cells.get(**H28, **OMS, seed=11, N=N, M=M) for M in (4, 1, 16))
        same = r4["28"]["per_puzzle"]["correct"] == r16["28"]["per_puzzle"]["correct"] if r4 and r16 else None
        rows.append([N, _acc(r4, 28), _acc(r1, 28), _acc(r16, 28), _mcnemar(r4, r1, 28), "n/a" if same is None else "yes" if same else "no",
                     _per_hint(r4, "fwd_mean", hints=[28]), _per_hint(r4, "U_mean", ".1f", [28]), _src(f4)])
    return md + _table(["N", "OMS M=4", "single order M=1", "OMS M=16", "McNemar M4 vs M1", "M4 ≡ M16 per puzzle",
                        "fwd (M=4)", "U", "source (M=4)"], rows)


def m_ablation_section(cells: Cells) -> list[str]:
    md = ["## M ablation, hint 28, N=128, n=100 (identical pools)", ""]
    _, r1 = cells.get(**H28, **OMS, seed=11, N=128, M=1)
    rows = []
    for M in (1, 2, 4, 8, 16, 32):
        f, r = cells.get(**H28, **OMS, seed=11, N=128, M=M)
        rows.append([M, _acc(r, 28), _mcnemar(r, r1, 28) if M > 1 else "", _per_hint(r, "fwd_mean", hints=[28]), _src(f)])
    return md + _table(["M", "accuracy", "McNemar vs M=1", "fwd/puzzle", "source"], rows)


def ablation_section(cells: Cells) -> list[str]:
    md = ["## App. C ablations (Table 7), hint 28, N=128, n=100", ""]
    base = dict(**H28, **OMS, seed=11, N=128, M=4)
    rows = [("OMS-bon, τ=0.7, M=4 (default)", base), ("OMS-bon, τ=0.7, M=16", dict(base, M=16)),
            ("random-σ proposal instead of top-prob", dict(base, proposal="random")),
            ("argmax cumulative log-weight instead of μ̃-rerank", dict(base, select="argmax_log_w"))]
    rows += [(f"τ={tau:g}", dict(base, tau=tau)) for tau in (0.3, 0.5, 1.0, 1.5)]
    return md + _table(["configuration", "accuracy", "U", "source"], [
        [label, _acc(r, 28), _per_hint(r, "U_mean", ".1f", [28]), _src(f)] for label, c in rows for f, r in [cells.get(**c)]])


def epsilon_section(path: Path) -> list[str]:
    s = load_result(path)["result"]["summary"]
    md = [f"## Order disagreement on OMS-bon pools (`{path.name}`)", "",
          f"{s['n_pools_ge2']}/{s['n_puzzles']} puzzles with ≥ 2 candidates. ε̂ = half-range of log p_σ(c) over "
          f"S = {s['S']} sampled orders, a lower bound on ε. Δ_top = μ̂(best) − μ̂(second best), with its paired SE over "
          f"the same S orders; Δ_min = closest-pair gap. M_emp = smallest M in {{1, 2, 4, ..., {s['M_max_tried']}}} whose "
          f"M-order estimate recovers the S-order winner with frequency ≥ {1 - s['delta']:.2f}; puzzles that never reach "
          f"it count as > {s['M_max_tried']} ({s['M_emp_n_not_reached']} such). M_pred = 8 ε̂²/Δ² · log(2|C|/δ) (MC sample-complexity proposition) at δ={s['delta']}, with Δ = Δ_min or Δ_top.", ""]
    rows = [[k, f"{v:.4g}" if isinstance(v, float) else v] for k, v in s.items() if k != "agreement_by_M"]
    return md + _table(["statistic", "value"], rows + [[f"agreement at M={M}", f"{v:.3f}"]
                                                        for M, v in s["agreement_by_M"].items()])


def timing_section(path: Path, out_dir: Path) -> list[str]:
    d = load_result(path)
    c, r, t = d["config"], d["result"], d["timing"]
    hints = "-".join(map(str, c["hints"]))
    evals = {"top_prob": out_dir / f"top_prob_h{hints}_n{c['n']}_gen{c['gen_seed']}.json",
             "oms": out_dir / (f"oms_N{c['N']}_M{c['M']}_tau{c['tau']:g}_top_prob_mu_rerank_h{hints}_n{c['n']}"
                               f"_seed{c['seed']}_gen{c['gen_seed']}.json")}
    evals = {k: load_result(f)["result"] if f.exists() else None for k, f in evals.items()}
    same = lambda k, h: "n/a" if evals[k] is None else (
        "yes" if evals[k][h]["per_puzzle"]["correct"] == r[h][k]["per_puzzle"]["correct"] else "NO")
    md = [f"## Wall clock per puzzle (`{path.name}`)", "",
          f"Each decoder sees one puzzle at a time (OMS-bon batches its N rollouts) on {d['meta']['gpu']}, power limit "
          f"{t['gpu_power_limit']}, after an untimed warm-up; mean seconds over n = {c['n']} puzzles. OMS-bon: "
          f"N = {c['N']}, M = {c['M']}, τ = {c['tau']:g}. `same` = per-puzzle outcomes identical to the eval cell.", ""]
    rows = []
    for h in map(str, c["hints"]):
        tp, om = (float(np.mean(t["s_per_puzzle"][h][k])) for k in ("top_prob", "oms"))
        rows.append([h, f"{tp:.4f}", f"{om:.3f}", f"{om / tp:.1f}×", _acc({h: r[h]["top_prob"]}, h),
                     same("top_prob", h), _acc({h: r[h]["oms"]}, h), same("oms", h)])
    return md + _table(["hint", "top-prob s/puzzle", "OMS-bon s/puzzle", "ratio", "top-prob acc", "same",
                        "OMS-bon acc", "same"], rows)


CLAIMS_NOTE = (
    "Verdicts: **Y** = the claim holds (direction and paired significance, p < 0.05, where a test applies); "
    "**weaker** = the direction holds but not every criterion; **N** = it does not hold. Paired tests are exact "
    "two-sided McNemar over the same puzzles (identical candidate pools only where stated). Criteria are in each row.")


def _accs(r, hints=HINTS) -> list[float] | None:
    return [r[str(h)]["accuracy"] for h in hints] if r else None


def _mc(ra, rb, h) -> dict:
    return mcnemar_exact(ra[str(h)]["per_puzzle"]["correct"], rb[str(h)]["per_puzzle"]["correct"])


def _verdict(direction: bool, strong: bool) -> str:
    return "Y" if direction and strong else "weaker" if direction else "N"


def claim_rows(cells: Cells, eps: dict | None) -> list[tuple[str, str, str]]:
    """(claim, evidence, verdict) for each qualitative Sudoku claim of the paper; eps = epsilon summary."""
    o, h28 = dict(**MAIN, **OMS, seed=11), dict(**H28, **OMS, seed=11)
    get = lambda **c: cells.get(**c)[1]
    na = lambda claim: (claim, "missing cells", "n/a")
    short = {"top_prob": "top-prob", "top_prob_margin": "top-prob-margin"}
    baselines = [(short.get(c["method"]) or (f"M=1 N={c['N']}" if c["method"] == "oms" else f"{c['method']} B={c['B']}"),
                  get(**c)) for _, c in main_rows() if not (c["method"] == "oms" and c["M"] != 1)]
    rows = []

    claim = "OMS-bon (N=512, M=4) beats every single-order baseline at every hint (n=150)"
    oms = get(**o, N=512, M=4)
    if oms and all(r for _, r in baselines):
        margins = [(oms[str(h)]["accuracy"] - r[str(h)]["accuracy"], _mc(oms, r, h)["p_two_sided"], label, h)
                   for label, r in baselines for h in HINTS]
        m, _, label, h = min(margins)
        p_max = max(t[1] for t in margins)
        rows.append((claim, f"smallest margin {m:+.3f} ({label}, h={h}); largest McNemar p {p_max:.2g}",
                     _verdict(m > 0, p_max < 0.05)))
    else:
        rows.append(na(claim))

    claim = "OMS-bon (N=512, M=4) beats every baseline given at least its forward passes at every hint"
    matched = [(label, r) for label, r in baselines
               if oms and r and all(r[str(h)]["fwd_mean"] >= oms[str(h)]["fwd_mean"] for h in HINTS)]
    if not (oms and all(r for _, r in baselines)):
        rows.append(na(claim))
    elif not matched:
        rows.append((claim, "no baseline has its budget", "n/a"))
    else:
        margins = [(oms[str(h)]["accuracy"] - r[str(h)]["accuracy"], _mc(oms, r, h)["p_two_sided"])
                   for _, r in matched for h in HINTS]
        m, p_max = min(d for d, _ in margins), max(p for _, p in margins)
        rows.append((claim, f"{len(matched)} matched baselines ({', '.join(label for label, _ in matched)}); "
                     f"smallest margin {m:+.3f}; largest McNemar p {p_max:.2g}", _verdict(m > 0, p_max < 0.05)))

    claim = "M=4 beats M=1 on identical pools (hint 28, n=100; N=128 and N=1024)"
    tests = {N: (get(**h28, N=N, M=4), get(**h28, N=N, M=1)) for N in (128, 1024)}
    if all(a and b for a, b in tests.values()):
        t = {N: _mc(a, b, 28) for N, (a, b) in tests.items()}
        rows.append((claim, "; ".join(f"N={N}: +{v['only_a']}/−{v['only_b']}, p={v['p_two_sided']:.2g}" for N, v in t.items()),
                     _verdict(all(v["only_a"] > v["only_b"] for v in t.values()), all(v["p_two_sided"] < 0.05 for v in t.values()))))
    else:
        rows.append(na(claim))

    claim = "Accuracy grows with N, with diminishing returns (M=4, hint 28, N=32..1024)"
    sc = {N: get(**h28, N=N, M=4) for N in (32, 64, 128, 256, 512, 1024)}
    if all(sc.values()):
        a = {N: r["28"]["accuracy"] for N, r in sc.items()}
        low, high = (a[128] - a[32]) / 2, (a[1024] - a[128]) / 3          # gain per doubling of N
        p = _mc(sc[1024], sc[32], 28)["p_two_sided"]
        rows.append((claim, " / ".join(f"{v:.2f}" for v in a.values()) + f"; gain per doubling {low:+.3f} (N=32→128) vs "
                     f"{high:+.3f} (N=128→1024); N=1024 vs N=32 McNemar p={p:.2g}",
                     _verdict(a[1024] > a[32], p < 0.05 and high < low)))
    else:
        rows.append(na(claim))

    base = dict(**h28, N=128, M=4)
    default = get(**base)
    claim = "Random-σ proposal gives ~0 accuracy (hint 28, N=128, M=4): criterion ≤ 0.02"
    r = get(**dict(base, proposal="random"))
    rows.append((claim, f"{r['28']['accuracy']:.3f} (default {default['28']['accuracy']:.3f})",
                 "Y" if r["28"]["accuracy"] <= 0.02 else "weaker" if r["28"]["accuracy"] <= 0.05 else "N")
                if r and default else na(claim))

    claim = "Argmax log-weight selection loses a large fraction (≥ 25%) of the μ̃-rerank accuracy (same pools)"
    r = get(**dict(base, select="argmax_log_w"))
    if r and default:
        lost, t = 1 - r["28"]["accuracy"] / default["28"]["accuracy"], _mc(default, r, 28)
        rows.append((claim, f"{r['28']['accuracy']:.3f} vs {default['28']['accuracy']:.3f} ({lost:.0%} lost); "
                     f"McNemar +{t['only_a']}/−{t['only_b']}, p={t['p_two_sided']:.2g}",
                     _verdict(lost >= 0.25, t["p_two_sided"] < 0.05)))
    else:
        rows.append(na(claim))

    claim = "τ: accuracy peaks at moderate τ ∈ {0.5, 0.7, 1.0} and is lowest at τ=0.3 (nearly deterministic)"
    taus = {tau: get(**dict(base, tau=tau)) for tau in (0.3, 0.5, 0.7, 1.0, 1.5)}
    if all(taus.values()):
        a = {tau: r["28"]["accuracy"] for tau, r in taus.items()}
        best = max(a, key=a.get)
        p = _mc(taus[best], taus[0.3], 28)["p_two_sided"]
        rows.append((claim, ", ".join(f"τ={tau:g}: {v:.2f}" for tau, v in a.items()) + f"; best vs τ=0.3 p={p:.2g}",
                     _verdict(best in (0.5, 0.7, 1.0) and min(a, key=a.get) == 0.3, p < 0.05)))
    else:
        rows.append(na(claim))

    claim = ("ε/Δ: few orders suffice in practice (median M_emp ≤ 4) while the MC bound with Δ_min is loose by "
             "≥ 4 orders of magnitude")
    if eps:
        ratio = eps["M_pred_delta_min_median"] / eps["M_emp_median"]
        rows.append((claim, f"ε̂/|μ̂| {eps['eps_over_absmu_mean']:.3f}, std over orders {eps['std_sigma_mean']:.2f} nats, "
                     f"median Δ_min {eps['delta_min_median']:.2g}, median Δ_top {eps['delta_top_median']:.2f} "
                     f"(> 2 paired SE in {eps['frac_delta_top_gt_2se']:.0%} of pools), M_pred(Δ_min) "
                     f"{eps['M_pred_delta_min_median']:.2g}, median M_emp {eps['M_emp_median']:g} "
                     f"({eps['M_emp_n_not_reached']} pools > {eps['M_max_tried']})",
                     _verdict(eps["M_emp_median"] <= 4, ratio >= 1e4)))
    else:
        rows.append(na(claim))

    claim = "Beam search saturates: B=1024 and B=2560 give identical per-puzzle outcomes at every hint"
    b1, b2 = get(**MAIN, method="beam", B=1024), get(**MAIN, method="beam", B=2560)
    if b1 and b2:
        same = sum(b1[str(h)]["per_puzzle"]["correct"] == b2[str(h)]["per_puzzle"]["correct"] for h in HINTS)
        rows.append((claim, f"identical at {same}/3 hints; accuracy " + " / ".join(f"{v:.3f}" for v in _accs(b2)),
                     "Y" if same == 3 else "N"))
    else:
        rows.append(na(claim))
    return rows


def claims_section(cells: Cells, eps: dict | None) -> list[str]:
    md = ["## Qualitative claims check", "", CLAIMS_NOTE, ""]
    return md + _table(["claim", "evidence", "holds"], [list(r) for r in claim_rows(cells, eps)])


def write_report(out_dir: Path, fig_dir: Path) -> None:
    cells = Cells(out_dir)
    md = ["# Sudoku results", "", "Generated by `python -m experiments.sudoku report` from the JSON files in this "
          "directory. Exact-match accuracy ± binomial SE sqrt(p(1-p)/n). Forward passes per puzzle are counted at the "
          "model call (one length-81 sequence = one pass); `formula` = N·(T−h) + U·M·T with scoring skipped when U = 1. "
          "U = distinct candidates scored. Puzzles: gen_seed 42; eval seed 11 unless "
          "stated. All puzzles of a hint level share one random stream (OMS-bon re-seeds per puzzle), so the binomial "
          "SE ignores seed variance; see the seed-replication table.", ""]
    eps_files = sorted(out_dir.glob("epsilon_*.json"))
    assert len(eps_files) <= 1, eps_files
    md += claims_section(cells, load_result(eps_files[0])["result"]["summary"] if eps_files else None)
    for section in (main_section, seed_section, scaling_section, m_ablation_section, ablation_section):
        md += section(cells)
    for p in sorted(out_dir.glob("epsilon_*.json")):
        md += epsilon_section(p)
    for p in sorted(out_dir.glob("timing_*.json")):
        md += timing_section(p, out_dir)
    for p in sorted(out_dir.glob("train_*.json")):
        d = load_result(p)
        r, hist = d["result"], d["result"]["history"]
        md += [f"## Training (`{p.name}`)", "",
               f"{r['param_count']:,} parameters; {d['config']['epochs']} epochs = {r['total_steps']} steps with "
               f"{r['warmup_steps']} warmup steps (wall clock: `timing` in the result file). Validation "
               f"loss (NELBO on the fixed 32-draw bank, nats/token): {hist[0]['val_loss']:.3f} "
               f"(epoch 1) → {hist[-1]['val_loss']:.3f} (epoch {hist[-1]['epoch']}). Figure: "
               "`results/figures/sudoku_training_curve.png`.", ""]
        plot_training_curve(hist, fig_dir / "sudoku_training_curve.png")
    (out_dir / "tables.md").write_text("\n".join(md))
    log.info("wrote %s", out_dir / "tables.md")


def plot_training_curve(history: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot([h["epoch"] for h in history], [h["val_loss"] for h in history], marker=".", color="tab:orange")
    ax.set_xlabel("epoch")
    ax.set_ylabel("val. NELBO (nats/token)")
    ax.set_title("Sudoku MDM training (fixed 32-draw validation bank)", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cmd_report(a) -> None:
    setup(0)  # no randomness here; configures logging and determinism like every entry point
    write_report(Path(a.out_dir), FIG_DIR)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(required=True)

    def add(name, func, **defaults):
        sp = sub.add_parser(name)
        sp.set_defaults(func=func)
        sp.add_argument("--out_dir", default=str(OUT_DIR))
        sp.add_argument("--overwrite", action="store_true")
        if name != "report":
            sp.add_argument("--ckpt", default=str(CHECKPOINT_DIR / "mdm_sudoku.pt"))
            sp.add_argument("--seed", type=int, default=defaults["seed"])
        return sp

    t = add("train", cmd_train, seed=42)
    for k, v in dict(d_model=128, n_heads=4, n_layers=4, d_ff=512, n_train=10_000, n_val=2_000, epochs=30,
                     batch_size=128, data_seed=0, val_bank_seed=2026).items():
        t.add_argument(f"--{k}", type=int, default=v)
    t.add_argument("--dropout", type=float, default=0.0)
    t.add_argument("--lr", type=float, default=3e-4)

    e = add("eval", cmd_eval, seed=11)
    e.add_argument("--method", required=True, choices=["top_prob", "top_prob_margin", "l2r", "beam", "oms"])
    e.add_argument("--hints", type=int, nargs="+", default=HINTS)
    e.add_argument("--n", type=int, default=150, help="puzzles per hint level")
    e.add_argument("--gen_seed", type=int, default=42)
    e.add_argument("--B", type=int, help="beam width (l2r, beam)")
    e.add_argument("--N", type=int, help="OMS-bon particles")
    e.add_argument("--M", type=int, nargs="+", default=[4], help="scoring orders; several values share the pools")
    e.add_argument("--tau", type=float, default=0.7, help="token temperature")
    e.add_argument("--proposal", default="top_prob", choices=["top_prob", "random"])
    e.add_argument("--select", default="mu_rerank", choices=["mu_rerank", "argmax_log_w"])

    s = add("epsilon", cmd_epsilon, seed=11)
    for k, v in dict(hint=28, n=60, N=128, S=256, gen_seed=42).items():
        s.add_argument(f"--{k}", type=int, default=v)
    s.add_argument("--tau", type=float, default=0.7)
    s.add_argument("--delta", type=float, default=0.05)

    w = add("time", cmd_time, seed=11)
    w.add_argument("--hints", type=int, nargs="+", default=HINTS)
    for k, v in dict(n=150, gen_seed=42, N=512, M=4).items():
        w.add_argument(f"--{k}", type=int, default=v)
    w.add_argument("--tau", type=float, default=0.7)

    add("report", cmd_report)
    a = p.parse_args()
    method = getattr(a, "method", None)
    if (method in ("l2r", "beam") and a.B is None) or (method == "oms" and a.N is None):
        p.error("--B is required for l2r/beam and --N for oms")
    a.func(a)


if __name__ == "__main__":
    main()
