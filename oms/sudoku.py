"""Sudoku: puzzles, tokenizer, training loss and decoders (paper Sec. 5.2, Table 2, App. C and E).

Tokens: PAD_ID = 0 and MASK_ID = 1 are reserved, digit d in 1..9 is token d + 1. A 9x9 grid is
flattened row-major to a length-81 sequence. A prompt is a dict {position: token} of hint cells.

    random_solved_grid, make_solved_dataset   training / validation grids (App. E, "Sudoku data")
    count_solutions, make_unique_puzzle,
    generate_puzzles                          unique-solution evaluation puzzles by greedy hint reduction
    subs_loss, ValidationBank, lr_at, train   the NELBO training loss (weight 1/t), its fixed-bank
                                              validation estimate (App. E training curve) and training
    ForwardCounter                            forward-pass accounting by instrumenting the model call
    greedy_decode                             top-prob / top-prob-margin baselines (Table 2)
    adaptive_beam_search                      beam search over the per-beam top-prob order (compute-matched baseline)
    oms_bon_decode                            OMS-bon (Algorithm 2: N independent rollouts, mu~-rerank) and
                                              the single-order (M=1) best-of-N arm
    pool_stats                                eps_hat, Delta_top (with paired SE), M_emp and the M of the MC
                                              sample-complexity bound (Prop. prop:mc) for a candidate pool
                                              scored under S shared orders

The L2R baselines use oms.orders.mdm_map_fixed_order_beam_bulk with the identity order.
"""
from __future__ import annotations

import logging
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .models import MASK_ID, PAD_ID, MDMTransformerV2, TransformerConfig
from .orders import log_p_sigma_batch, random_orders
from .stats import empirical_M

T = 81           # sequence length (cells)
VOCAB_SIZE = 11  # PAD, MASK, digits 1..9
N_DIGITS = 9
LOSS_EPS = 1e-3  # t ~ Unif(LOSS_EPS, 1 - LOSS_EPS)

log = logging.getLogger("oms.sudoku")

_BASE_GRID = np.array([
    [1, 2, 3, 4, 5, 6, 7, 8, 9],
    [4, 5, 6, 7, 8, 9, 1, 2, 3],
    [7, 8, 9, 1, 2, 3, 4, 5, 6],
    [2, 3, 4, 5, 6, 7, 8, 9, 1],
    [5, 6, 7, 8, 9, 1, 2, 3, 4],
    [8, 9, 1, 2, 3, 4, 5, 6, 7],
    [3, 4, 5, 6, 7, 8, 9, 1, 2],
    [6, 7, 8, 9, 1, 2, 3, 4, 5],
    [9, 1, 2, 3, 4, 5, 6, 7, 8],
], dtype=np.int8)


# ---------------------------------------------------------------------------------------------
# Grids and puzzles
# ---------------------------------------------------------------------------------------------

def random_solved_grid(rng: np.random.Generator) -> np.ndarray:
    """A valid solved grid (9, 9) int8: the base grid under random validity-preserving symmetries.

    Composes a digit relabelling, row permutations within each band, a band permutation, column
    permutations within each stack, a stack permutation and, with probability 1/2, a transpose.
    """
    lut = np.zeros(10, dtype=np.int8)
    lut[1:] = rng.permutation(9) + 1
    g = lut[_BASE_GRID]
    for band in range(3):
        g[3 * band:3 * band + 3] = g[rng.permutation(3) + 3 * band]
    g = g[np.concatenate([np.arange(3 * b, 3 * b + 3) for b in rng.permutation(3)])]
    for stack in range(3):
        g[:, 3 * stack:3 * stack + 3] = g[:, rng.permutation(3) + 3 * stack]
    g = g[:, np.concatenate([np.arange(3 * s, 3 * s + 3) for s in rng.permutation(3)])]
    if rng.random() < 0.5:
        g = g.T
    return g.copy()


def make_solved_dataset(n: int, rng: np.random.Generator) -> torch.LongTensor:
    """(n, 81) token ids of n random solved grids."""
    return torch.from_numpy(np.stack([random_solved_grid(rng).reshape(-1).astype(np.int64) + 1
                                      for _ in range(n)]))


def is_valid_solution(grid: np.ndarray) -> bool:
    """True iff every row, column and 3x3 box of the (9, 9) grid holds each digit 1..9 once."""
    if grid.shape != (9, 9):
        return False
    units = [grid[i] for i in range(9)] + [grid[:, i] for i in range(9)]
    units += [grid[r:r + 3, c:c + 3].ravel() for r in (0, 3, 6) for c in (0, 3, 6)]
    return all(set(u.tolist()) == set(range(1, 10)) for u in units)


def count_solutions(hint_grid: np.ndarray, cap: int = 2) -> int:
    """min(cap, number of solutions) of a (9, 9) grid with 0 at blank cells.

    Complete backtracking search over the blank cells in row-major order (digits tried 1..9),
    stopping as soon as `cap` solutions are found. Returns 0 if the hints already conflict.
    """
    g = hint_grid.astype(np.int8).copy()
    row_used, col_used, box_used = ([set() for _ in range(9)] for _ in range(3))
    blanks = []
    for i in range(9):
        for j in range(9):
            v, b = int(g[i, j]), 3 * (i // 3) + j // 3
            if v == 0:
                blanks.append((i, j, b))
            elif v in row_used[i] or v in col_used[j] or v in box_used[b]:
                return 0
            else:
                row_used[i].add(v), col_used[j].add(v), box_used[b].add(v)
    count = 0

    def backtrack(k: int) -> None:
        nonlocal count
        if k == len(blanks):
            count += 1
            return
        i, j, b = blanks[k]
        for v in range(1, 10):
            if v in row_used[i] or v in col_used[j] or v in box_used[b]:
                continue
            row_used[i].add(v), col_used[j].add(v), box_used[b].add(v)
            backtrack(k + 1)
            row_used[i].remove(v), col_used[j].remove(v), box_used[b].remove(v)
            if count >= cap:
                return

    backtrack(0)
    return min(count, cap)


def make_unique_puzzle(grid: np.ndarray, n_hints: int, rng: np.random.Generator,
                       max_restarts: int = 3) -> dict[int, int] | None:
    """Greedy hint reduction: remove cells of `grid` in random order, keeping a removal only if
    the puzzle still has a unique solution, until `n_hints` remain. Up to `max_restarts` random
    removal orders are tried; returns the prompt {position: token} or None if all fail.
    """
    for _ in range(max_restarts):
        state = grid.astype(np.int8).copy()
        positions = list(range(T))
        rng.shuffle(positions)
        n_left = T
        for p in positions:
            if n_left <= n_hints:
                break
            saved = state.flat[p]
            state.flat[p] = 0
            if count_solutions(state, cap=2) == 1:
                n_left -= 1
            else:
                state.flat[p] = saved
        if n_left == n_hints:
            return {p: int(v) + 1 for p, v in enumerate(state.reshape(-1)) if v != 0}
    return None


def generate_puzzles(n: int, n_hints: int, rng: np.random.Generator) -> tuple[list[dict], list[np.ndarray]]:
    """n unique-solution puzzles with exactly `n_hints` hints, and their (9, 9) solutions.

    Draws a fresh solved grid per attempt; a grid whose hint reduction fails is discarded.
    The puzzles for n are a prefix of those for any larger n (same rng).
    """
    prompts, solutions = [], []
    for _ in range(50 * n):
        if len(prompts) == n:
            break
        grid = random_solved_grid(rng)
        prompt = make_unique_puzzle(grid, n_hints, rng)
        if prompt is not None:
            assert is_valid_solution(grid) and all(grid.flat[p] + 1 == v for p, v in prompt.items())
            prompts.append(prompt)
            solutions.append(grid)
    if len(prompts) < n:
        raise RuntimeError(f"built only {len(prompts)}/{n} puzzles at {n_hints} hints")
    return prompts, solutions


def is_exact_match(tokens, solution: np.ndarray) -> bool:
    """Exact-match metric: the decoded (81,) token sequence equals the (unique) solution."""
    return bool(np.array_equal(np.asarray(tokens, dtype=np.int64) - 1, solution.reshape(-1)))


def prompt_state(prompt: dict[int, int], device) -> torch.LongTensor:
    """(T,) sequence with the hint tokens revealed and every other position MASK."""
    x = torch.full((T,), MASK_ID, dtype=torch.long, device=device)
    for p, v in prompt.items():
        x[p] = v
    return x


# ---------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------

def subs_loss(model, x: torch.LongTensor) -> torch.Tensor:
    """Masked-diffusion NELBO of a batch x (B, T), in nats per token.

    Draws t ~ Unif(eps, 1-eps) per sequence, masks each position independently with probability
    t, and returns
        mean_b [ 1/t_b * sum_{masked i} -log p(x_i | unmasked) ] / T,
    the continuous-time NELBO (linear schedule) per token; a sequence with no masked position
    contributes 0. In expectation T * loss = sum_k W_k c_k, where c_k is the cross-entropy of one
    more position given k uniformly chosen revealed ones and W_k = 1 up to the eps truncation,
    i.e. -mu~ for a denoiser without time input.
    """
    B, T_ = x.shape
    t = torch.rand(B, device=x.device) * (1.0 - 2 * LOSS_EPS) + LOSS_EPS             # (B,)
    mask = torch.rand(B, T_, device=x.device) < t[:, None]                          # (B, T)
    logp = F.log_softmax(model(torch.where(mask, torch.full_like(x, MASK_ID), x)), dim=-1)  # (B, T, V)
    nll = -logp.gather(-1, x.unsqueeze(-1)).squeeze(-1) * mask.float()              # (B, T)
    return (nll.sum(dim=1) / t).mean() / T_


class ValidationBank:
    """A fixed bank of n_mc (t, mask) draws for every validation grid, so the validation loss
    is a deterministic function of the weights (a smooth curve across epochs).

    Every (draw, grid) pair has its own t, so the bank is a fixed sample of subs_loss draws and its
    expectation is the NELBO (a t shared by all grids of a draw would weight the reveal steps
    unevenly). t uses a CPU generator seeded `seed`, the masks one seeded `seed + 1`. A row with no
    masked position contributes 0 (as in subs_loss).
    """

    def __init__(self, n_val: int, n_mc: int, seed: int, device):
        self.t = torch.rand(n_mc, n_val, generator=torch.Generator().manual_seed(seed)).to(device) \
            * (1.0 - 2 * LOSS_EPS) + LOSS_EPS                                       # (n_mc, n_val)
        self.mask = torch.rand(n_mc, n_val, T, generator=torch.Generator().manual_seed(seed + 1)).to(device) \
            < self.t[:, :, None]                                                    # (n_mc, n_val, T)

    @torch.no_grad()
    def loss(self, model, val: torch.LongTensor, batch: int = 256) -> float:
        """Mean over grids and bank draws of the NELBO, as in subs_loss (nats per token)."""
        model.eval()
        total = 0.0
        for s in range(0, val.size(0), batch):
            xb, mb, tb = val[s:s + batch], self.mask[:, s:s + batch], self.t[:, s:s + batch]  # (b, T), (n_mc, b, T), (n_mc, b)
            avg = 0.0
            for k in range(len(self.t)):
                logp = F.log_softmax(model(torch.where(mb[k], torch.full_like(xb, MASK_ID), xb)), dim=-1)
                nll = -logp.gather(-1, xb.unsqueeze(-1)).squeeze(-1) * mb[k].float()  # (b, T)
                avg += (nll.sum(dim=1) / tb[k]).mean().item() / T
            total += avg / len(self.t) * xb.size(0)
        model.train()
        return total / val.size(0)


def lr_at(step: int, total_steps: int, lr: float, warmup: int) -> float:
    """Linear warmup, constant, then a cosine decay to 0.1 * lr over the last 20% of steps."""
    if step < warmup:
        return lr * step / max(1, warmup)
    u = (step - warmup) / max(1, total_steps - warmup)
    if u < 0.8:
        return lr
    return lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * (u - 0.8) / 0.2)))


def train(cfg: TransformerConfig, n_train: int, n_val: int, epochs: int, batch_size: int, lr: float,
          data_seed: int, val_bank_seed: int, device, val_n_mc: int = 32):
    """Train the Sudoku MDM with AdamW (wd 0.01, betas (0.9, 0.95)), grad-norm clip 1, the lr_at
    schedule with warmup min(500, total_steps // 20), and the final-epoch weights kept.

    The caller seeds the global RNGs (model init, masking, batch shuffling). Training grids use
    np.random.default_rng(data_seed), validation grids default_rng(data_seed + 1).
    Returns (model, history, wall-clock seconds per epoch).
    """
    train_grids = make_solved_dataset(n_train, np.random.default_rng(data_seed)).to(device)  # (n_train, T)
    val_grids = make_solved_dataset(n_val, np.random.default_rng(data_seed + 1)).to(device)  # (n_val, T)
    model = MDMTransformerV2(cfg, dropout=cfg.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    loader = DataLoader(TensorDataset(train_grids), batch_size=batch_size, shuffle=True)
    total_steps = epochs * len(loader)
    warmup = min(500, total_steps // 20)
    bank = ValidationBank(n_val, val_n_mc, val_bank_seed, device)

    history, epoch_s, step, t0 = [], [], 0, time.time()
    for epoch in range(1, epochs + 1):
        total = 0.0
        for (xb,) in loader:
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total_steps, lr, warmup)
            loss = subs_loss(model, xb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            total += loss.item() * xb.size(0)
        history.append({"epoch": epoch, "train_loss": total / n_train, "val_loss": bank.loss(model, val_grids),
                        "lr": lr_at(step, total_steps, lr, warmup)})
        epoch_s.append(time.time() - t0)
        log.info("epoch %2d/%d | train %.4f | val %.4f", epoch, epochs, history[-1]["train_loss"],
                 history[-1]["val_loss"])
    return model.eval(), {"history": history, "total_steps": total_steps, "warmup_steps": warmup}, epoch_s


# ---------------------------------------------------------------------------------------------
# Decoders
# ---------------------------------------------------------------------------------------------

class ForwardCounter(nn.Module):
    """Wraps a model and counts forward passes: n_rows += batch size on every call.

    One forward pass = one length-T sequence through the network, so a batched call on B
    sequences counts B. Every decoder below reads its cost from `n_rows`.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model, self.n_rows = model, 0

    def forward(self, x: torch.LongTensor) -> torch.Tensor:
        self.n_rows += x.shape[0]
        return self.model(x)


@torch.no_grad()
def greedy_decode(model, prompts: list[dict[int, int]], margin: bool, max_batch: int = 512) -> list[list[int]]:
    """Deterministic adaptive greedy decoding of all prompts at once (top-prob baselines).

    Each step reveals, per puzzle, the masked position with the highest top-1 log-probability
    (top-prob) or the largest top-1 minus top-2 log-probability gap (top-prob-margin), and
    writes its argmax token. All prompts must have the same number of hints.
    """
    device = next(model.parameters()).device
    assert len({len(p) for p in prompts}) == 1, "all prompts must have the same hint count"
    state = torch.stack([prompt_state(p, device) for p in prompts])                 # (n, T)
    rows = torch.arange(len(prompts), device=device)
    for _ in range(T - len(prompts[0])):
        logp = torch.cat([F.log_softmax(model(state[s:s + max_batch]), dim=-1)
                          for s in range(0, len(prompts), max_batch)])              # (n, T, V)
        if margin:
            top2 = logp.topk(2, dim=-1)
            score, tok = top2.values[..., 0] - top2.values[..., 1], top2.indices[..., 0]  # (n, T)
        else:
            score, tok = logp.max(dim=-1)                                           # (n, T)
        pos = torch.where(state == MASK_ID, score, torch.full_like(score, -math.inf)).argmax(dim=-1)  # (n,)
        state[rows, pos] = tok[rows, pos]
    return state.cpu().tolist()


@torch.no_grad()
def adaptive_beam_search(model, prompt: dict[int, int], beam_width: int) -> list[int]:
    """Width-B beam search in which every beam reveals its own top-prob position.

    Each step expands every beam by the 9 digits at its most confident masked position and keeps
    the B partial sequences with the highest cumulative log-probability (each beam's score is
    log p under its own adaptive order). Returns the best completed sequence.
    """
    device = next(model.parameters()).device
    x = prompt_state(prompt, device)[None]                                          # (1, T)
    logw = torch.zeros(1, device=device)                                            # (b,)
    for _ in range(T - len(prompt)):
        b = x.size(0)
        rows = torch.arange(b, device=device)
        logp = F.log_softmax(model(x), dim=-1)                                      # (b, T, V)
        conf = logp.max(dim=-1).values.masked_fill(x != MASK_ID, -math.inf)        # (b, T)
        pos = conf.argmax(dim=-1)                                                   # (b,)
        row_lp = logp[rows, pos, :].clone()                                         # (b, V)
        row_lp[:, PAD_ID] = row_lp[:, MASK_ID] = -math.inf
        vals, toks = row_lp.topk(N_DIGITS, dim=-1)                                  # (b, 9)
        cand = (logw.unsqueeze(1) + vals).reshape(-1)                               # (b * 9,)
        keep = cand.topk(min(beam_width, cand.numel())).indices                    # (b',)
        src, col = keep // N_DIGITS, keep % N_DIGITS
        x = x[src].clone()
        x[torch.arange(x.size(0), device=device), pos[src]] = toks[src, col]
        logw = cand[keep]
    return x[int(logw.argmax())].tolist()


@torch.no_grad()
def oms_bon_decode(model: ForwardCounter, prompt: dict[int, int], N: int, Ms: list[int], temperature: float,
                   seed: int, proposal: str = "top_prob", select: str = "mu_rerank") -> dict:
    """OMS-bon (Algorithm 2): N independent stochastic rollouts, deduplicated, reranked by an M-order mu~ estimate.

    Rollouts: each of the N particles repeatedly picks a masked position (proposal "top_prob": its
    most confident one; "random": the next position of its own uniformly random order) and samples
    the token from softmax(log p / temperature).

    Selection over the U distinct completions: "mu_rerank" returns, for every M in Ms, the
    argmax of mu_hat_M(c) = mean over M i.i.d. uniform orders (shared by all candidates) of
    log p_sigma(c) over all 81 cells; M = 1 is best-of-N with single-order scoring. The orders for
    every M are drawn from the same post-rollout RNG state, so separate runs with one M each give
    the same results. "argmax_log_w" returns the particle with the largest cumulative log-probability
    of its sampled tokens (no scoring passes).

    The torch RNG is re-seeded with `seed` at the start of every call, so all puzzles see the same
    random stream and the same scoring orders.
    With proposal "random" the particle orders come from np.random.RandomState(seed).

    Returns {"choice": {M: tokens}, "pool": distinct completions (first-occurrence order),
    "rollout_passes", "score_passes": {M: passes}} with passes read from `model`.
    """
    device = next(model.parameters()).device
    torch.manual_seed(seed)
    free = [j for j in range(T) if j not in prompt]                                 # positions to decode
    L = len(free)
    x = prompt_state(prompt, device).repeat(N, 1)                                   # (N, T)
    if proposal == "random":
        perm_rng = np.random.RandomState(seed)
        orders = torch.from_numpy(np.stack([np.array(free)[perm_rng.permutation(L)] for _ in range(N)])).to(device)  # (N, L)
    else:
        assert proposal == "top_prob", proposal
    log_w = torch.zeros(N, device=device)                                           # (N,) cumulative log p of sampled tokens
    rows = torch.arange(N, device=device)
    passes0 = model.n_rows
    for t in range(L):
        logp = F.log_softmax(model(x), dim=-1)                                      # (N, T, V)
        if proposal == "top_prob":
            pos = logp.max(dim=-1).values.masked_fill(x != MASK_ID, -math.inf).argmax(dim=-1)  # (N,)
        else:
            pos = orders[:, t]
        row_logp = logp[rows, pos, :]                                               # (N, V)
        tok = torch.distributions.Categorical(logits=row_logp / temperature).sample()  # (N,)
        log_w = log_w + row_logp[rows, tok]
        x[rows, pos] = tok
    out = {"pool": list(dict.fromkeys(tuple(s) for s in x.tolist())), "rollout_passes": model.n_rows - passes0,
           "choice": {}, "score_passes": {}}
    pool, U = out["pool"], len(out["pool"])
    if select == "argmax_log_w":
        out["choice"] = {M: x[int(log_w.argmax().item())].tolist() for M in Ms}
        out["score_passes"] = {M: 0 for M in Ms}
        return out
    assert select == "mu_rerank", select
    cand = torch.tensor(pool, device=device)                                       # (U, T)
    for M in Ms:
        passes1 = model.n_rows
        if U == 1:
            out["choice"][M] = list(pool[0])
        else:
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                sigmas = random_orders(M, T, device)                                # (M, T)
            lp = log_p_sigma_batch(model, cand.repeat_interleave(M, dim=0), sigmas.repeat(U, 1))  # (U * M,)
            out["choice"][M] = list(pool[int(lp.view(U, M).mean(dim=1).argmax().item())])
        out["score_passes"][M] = model.n_rows - passes1
    return out


# ---------------------------------------------------------------------------------------------
# Order disagreement on candidate pools (eps / Delta / M table)
# ---------------------------------------------------------------------------------------------

def pool_stats(lp: np.ndarray, delta: float, rng) -> dict:
    """Order-disagreement statistics of one pool from lp (C, S) = log p_sigma(c) on S shared orders."""
    C, S = lp.shape
    mu = lp.mean(axis=1)                                                            # (C,)
    eps_hat = 0.5 * (lp.max(axis=1) - lp.min(axis=1))                               # (C,) lower bound on eps(c)
    best, second = np.argsort(-mu, kind="stable")[:2]
    d_top = mu[best] - mu[second]
    d_min = float(np.min(np.diff(np.sort(mu))))
    eps = float(eps_hat.max())
    M_emp, rates = empirical_M(lp, rng, delta)
    m_pred = lambda d: float(8 * eps ** 2 / d ** 2 * np.log(2 * C / delta)) if d > 0 else float("inf")
    return {"pool_size": C, "eps_hat_max": eps, "eps_hat_mean": float(eps_hat.mean()),
            "std_sigma_mean": float(lp.std(axis=1, ddof=1).mean()), "mu_mean": float(mu.mean()),
            "eps_over_absmu": float(eps_hat.mean() / abs(mu.mean())), "delta_min": d_min, "delta_top": float(d_top),
            "delta_top_paired_se": float((lp[best] - lp[second]).std(ddof=1) / np.sqrt(S)),
            "M_pred_delta_min": m_pred(d_min), "M_pred_delta_top": m_pred(d_top), "M_emp": M_emp,
            "agreement_by_M": rates, "winner": int(best)}
