"""Decoding orders, per-order log-likelihood, and per-order beam search for the small MDMs.

An order sigma is a permutation of [0, T): sigma[k] is the position revealed at step k. The
per-order likelihood of an AO-ARM / MDM is

    log p_sigma(x) = sum_k log p(x_{sigma[k]} | x_{sigma[:k]}),

and the order-marginalised log-likelihood is mu~(x) = E_{sigma ~ Unif} log p_sigma(x). OMS
estimates mu~(x) by averaging log p_sigma(x) over M orders drawn i.i.d. uniformly and shared
by every candidate x (Algorithm 1 of the paper).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .models import MASK_ID


def random_orders(M: int, T: int, device) -> torch.LongTensor:
    """M i.i.d. uniform permutations of [0, T), as an (M, T) tensor (argsort of uniform keys)."""
    return torch.rand(M, T, device=device).argsort(dim=1)


@torch.no_grad()
def log_p_sigma_batch(model, xs: torch.LongTensor, sigmas: torch.LongTensor) -> torch.Tensor:
    """log p_sigma(x) for each row: xs (M, T) targets, sigmas (M, T) orders -> (M,) log-probs.

    Starts from the all-MASK sequence and reveals one position per step, so it costs T forward
    passes on a batch of M rows however the (sequence, order) pairs are packed.
    """
    model.eval()
    M, T = xs.shape
    assert sigmas.shape == (M, T)
    current = torch.full_like(xs, MASK_ID)                    # (M, T)
    out = torch.zeros(M, device=xs.device)                    # (M,)
    rows = torch.arange(M, device=xs.device)
    for t in range(T):
        logp = F.log_softmax(model(current), dim=-1)          # (M, T, V)
        pos = sigmas[:, t]                                    # (M,)
        vals = xs[rows, pos]                                  # (M,)
        out = out + logp[rows, pos, vals]
        current[rows, pos] = vals
    return out


@torch.no_grad()
def mdm_map_fixed_order_beam_bulk(
    model,
    sigmas: list[list[int]],
    T: int,
    prompts: list[dict[int, int] | None] | None = None,
    beam_width: int = 512,
    max_batch: int = 32_768,
) -> tuple[list[list[int]], list[float], dict]:
    """Per-order beam search (Algorithm 3) for P (prompt, order) pairs at once.

    Pair i decodes the positions of sigmas[i] that are not in prompts[i] (a dict position ->
    token), in that order, keeping the beam_width highest-scoring partial sequences. The score
    is the sum of log p over decoded positions, so prompt tokens are conditioned on, not scored.
    All pairs must have the same number of positions to decode. The P beams are packed into one
    (P * B, T) batch per step.

    Returns (best sequence per pair, its score, stats).
    """
    model.eval()
    device = next(model.parameters()).device
    P = len(sigmas)
    prompts = [None] * P if prompts is None else prompts
    assert len(prompts) == P

    comp_orders: list[list[int]] = []                         # positions left to decode, in order
    init_states = []
    for sigma, prompt in zip(sigmas, prompts):
        assert len(sigma) == T and set(sigma) == set(range(T))
        prompted = dict(prompt) if prompt else {}
        comp_orders.append([p for p in sigma if p not in prompted])
        st = torch.full((T,), MASK_ID, dtype=torch.long, device=device)
        for p, v in prompted.items():
            st[p] = v
        init_states.append(st)
    Lc = len(comp_orders[0])
    assert all(len(co) == Lc for co in comp_orders)

    states = torch.stack(init_states, dim=0).unsqueeze(1)     # (P, 1, T)
    scores = torch.zeros(P, 1, device=device)                 # (P, 1)
    stats = {"steps": 0, "max_batch": P}
    for step in range(Lc):
        P_, B, T_ = states.shape
        stats["steps"] += 1
        stats["max_batch"] = max(stats["max_batch"], P_ * B)
        flat_states = states.view(P_ * B, T_)                 # (P*B, T)
        pos_per_pair = torch.tensor([comp_orders[i][step] for i in range(P_)], device=device)  # (P,)
        pos_per_state = pos_per_pair.unsqueeze(1).expand(P_, B).reshape(-1)                  # (P*B,)
        chunks = []
        for start in range(0, P_ * B, max_batch):             # bound activation memory
            end = min(start + max_batch, P_ * B)
            logp_c = F.log_softmax(model(flat_states[start:end]), dim=-1)                    # (chunk, T, V)
            chunks.append(logp_c[torch.arange(end - start, device=device), pos_per_state[start:end]])
        V = chunks[0].size(-1)
        lp_at_pos = torch.cat(chunks, dim=0).view(P_, B, V)   # (P, B, V)
        flat_cand = (scores.unsqueeze(-1) + lp_at_pos).view(P_, B * V)                       # (P, B*V)
        top = torch.topk(flat_cand, min(beam_width, B * V), dim=1)
        K = top.values.size(1)
        beam_idx = (top.indices // V).long()                  # (P, K) parent beam
        tok_idx = (top.indices % V).long()                    # (P, K) token placed
        states = torch.gather(states, 1, beam_idx.unsqueeze(-1).expand(P_, K, T_)).clone()    # (P, K, T)
        states.scatter_(2, pos_per_pair.view(P_, 1, 1).expand(P_, K, 1), tok_idx.unsqueeze(-1))
        scores = top.values

    best_idx = scores.argmax(dim=1)                           # (P,)
    rows = torch.arange(P, device=device)
    return states[rows, best_idx].cpu().tolist(), scores[rows, best_idx].cpu().tolist(), stats
