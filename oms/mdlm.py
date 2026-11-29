"""MDLM-OWT: the pretrained masked diffusion LM of Sahoo et al. (2024), kuleshov-group/mdlm-owt.

Model and data (App. E, "MDLM-OWT checkpoint")
    MDLMBackbone, load_model        inference-only port of the released DiT (the model code of
                                    https://github.com/kuleshov-group/mdlm, Apache-2.0); pinned weights
    checkpoint_config, build_backbone
    load_tokenizer                  GPT-2 BPE
    wikitext_passages               prompts (§3.3) and infilling passages (§5.4)
Orders (§3.3, Fig. 2)
    beam_orders                     the K beam-search orders: L2R, R2L, K-2 random
    prompt_first_orders             random orders that reveal the prompt first (scoring orders)
Per-order scoring and decoding, one revealed position per forward pass
    log_p_order, score_pool         log p_sigma(x) of whole sequences or of an infilled span
    beam_search                     per-order beam search (App. "Per-order beam search", Alg. 3)
    ancestral_infill, beam_infill   infilling pool and adaptive top-prob beam search (§5.4)
Statistics
    pairwise_spearman, pairwise_hamming, distinct_1, span_metrics     Fig. 2, App. D, §5.4
    disagreement_stats                                                eps / Delta statistics (empirical M: oms.stats)
"""
from __future__ import annotations

import json
import math
from collections import Counter
from itertools import combinations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

from .utils import DEVICE

# Pinned external assets. The model code of MODEL_REPO imports flash_attn; we do not run it.
# Only its config and weights are downloaded, into the inference-only port below.
MODEL_REPO, MODEL_REVISION = "kuleshov-group/mdlm-owt", "d0958fa851335ece6c15260ce0025f030673c0fb"
TOKENIZER_REPO, TOKENIZER_REVISION = "openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e"
DATASET_REPO, DATASET_REVISION = "Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3"
DATASET_FILE = "wikitext-103-raw-v1/validation-00000-of-00001.parquet"
MASK_ID = 50257  # [MASK] is appended to GPT-2's 50257 BPE tokens (vocab 50258)


# ---------------------------------------------------------------------------------------------
# Model. A line-by-line port of the checkpoint's modeling_mdlm.py (eval mode, no dropout, no time
# conditioning) with flash-attention replaced by torch SDPA and its rotary kernel by the same
# formula in PyTorch. The bf16 autocast regions and dtypes are those of the released code, so
# logits are bf16. The released code runs `modulate` and the gated residual add as torch.jit
# fused kernels, which upcast their bf16 inputs and keep every intermediate in fp32; the two
# functions below do the same, which reproduces the released model's logits bit for bit.
# ---------------------------------------------------------------------------------------------

class LayerNorm(nn.Module):
    """LayerNorm without bias, computed in fp32 outside autocast."""

    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.dim = dim

    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            x = F.layer_norm(x.float(), [self.dim])
        return x * self.weight[None, None, :]


def modulate(x, shift, scale):
    """x * (1 + scale) + shift, all in fp32 (see the note above)."""
    return x * (1 + scale.float()) + shift.float()


def gated_residual(x, gate, h):
    """x + gate * h, all in fp32 (see the note above)."""
    return x + gate.float() * h.float()


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


class Rotary(nn.Module):
    def __init__(self, dim: int, base: int = 10_000):
        super().__init__()
        self.register_buffer("inv_freq", 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim)))

    def forward(self, T: int, device):
        """cos, sin of shape (1, T, 3, 1, head_dim) for the packed (q, k, v); identity on v."""
        t = torch.arange(T, device=device).type_as(self.inv_freq)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq.clone())
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos()[None, :, None, None, :].repeat(1, 1, 3, 1, 1)
        sin = emb.sin()[None, :, None, None, :].repeat(1, 1, 3, 1, 1)
        cos[:, :, 2].fill_(1.0)
        sin[:, :, 2].fill_(0.0)
        return cos, sin


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden: int, freq_dim: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(freq_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.freq_dim = freq_dim

    def forward(self, t):  # (B,) -> (B, hidden)
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10_000) * torch.arange(half, dtype=torch.float32) / half).to(t.device)
        args = t[:, None].float() * freqs[None]
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1))


class DDiTBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, cond_dim: int, mlp_ratio: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.norm1 = LayerNorm(dim)
        self.attn_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attn_out = nn.Linear(dim, dim, bias=False)
        self.norm2 = LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_ratio * dim), nn.GELU(approximate="tanh"),
                                 nn.Linear(mlp_ratio * dim, dim))
        self.adaLN_modulation = nn.Linear(cond_dim, 6 * dim)

    def forward(self, x, cos_sin, c):  # x (B, T, D), c (B, cond_dim) -> (B, T, D)
        B, T, D = x.shape
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            self.adaLN_modulation(c)[:, None].chunk(6, dim=2)                    # each (B, 1, D)
        qkv = self.attn_qkv(modulate(self.norm1(x), shift_msa, scale_msa))
        qkv = qkv.view(B, T, 3, self.n_heads, D // self.n_heads)                 # (B, T, 3, H, d)
        with torch.autocast("cuda", enabled=False):
            cos, sin = cos_sin
            qkv = qkv * cos.to(qkv.dtype) + rotate_half(qkv) * sin.to(qkv.dtype)
        q, k, v = (t.transpose(1, 2) for t in qkv.unbind(dim=2))                 # each (B, H, T, d)
        h = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        h = h.transpose(1, 2).contiguous().reshape(B, T, D)
        x = gated_residual(x, gate_msa, self.attn_out(h))
        return gated_residual(x, gate_mlp, self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp)))


class FinalLayer(nn.Module):
    def __init__(self, dim: int, vocab: int, cond_dim: int):
        super().__init__()
        self.norm_final = LayerNorm(dim)
        self.linear = nn.Linear(dim, vocab)
        self.adaLN_modulation = nn.Linear(cond_dim, 2 * dim)

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c)[:, None].chunk(2, dim=2)
        return self.linear(modulate(self.norm_final(x), shift, scale))


class MDLMBackbone(nn.Module):
    """Bidirectional DiT. forward: tokens (B, T) with MASK_ID at hidden positions -> bf16 logits (B, T, V).

    The logits include the [MASK] entry: callers decide whether it enters the softmax (it does in
    scoring and beam search, as in the paper's runs; it is excluded when sampling).
    """

    def __init__(self, vocab_size: int, hidden_dim: int, n_heads: int, n_blocks: int, cond_dim: int):
        super().__init__()
        # Module names match the checkpoint's state-dict keys (minus the "backbone." prefix).
        self.vocab_embed = nn.Module()
        self.vocab_embed.embedding = nn.Parameter(torch.empty(vocab_size, hidden_dim))
        self.sigma_map = TimestepEmbedder(cond_dim)
        self.rotary_emb = Rotary(hidden_dim // n_heads)
        self.blocks = nn.ModuleList(DDiTBlock(hidden_dim, n_heads, cond_dim) for _ in range(n_blocks))
        self.output_layer = FinalLayer(hidden_dim, vocab_size, cond_dim)

    def forward(self, tokens: torch.LongTensor) -> torch.Tensor:
        B, T = tokens.shape
        x = self.vocab_embed.embedding[tokens]                                   # (B, T, D) fp32
        c = F.silu(self.sigma_map(torch.zeros(B, device=tokens.device)))         # time conditioning off
        cos_sin = self.rotary_emb(T, tokens.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=tokens.is_cuda):  # fp32 on CPU (tests)
            for block in self.blocks:
                x = block(x, cos_sin, c)
            return self.output_layer(x, c)                                       # (B, T, V) bf16


def checkpoint_config() -> dict:
    """config.json of the checkpoint at MODEL_REVISION."""
    from huggingface_hub import hf_hub_download
    with open(hf_hub_download(MODEL_REPO, "config.json", revision=MODEL_REVISION)) as f:
        return json.load(f)


def build_backbone(cfg: dict) -> MDLMBackbone:
    assert not cfg["time_conditioning"]
    return MDLMBackbone(cfg["vocab_size"], cfg["hidden_dim"], cfg["n_heads"], cfg["n_blocks"], cfg["cond_dim"])


def load_model(device=DEVICE) -> MDLMBackbone:
    """The released checkpoint at MODEL_REVISION, in eval mode (169,627,218 parameters)."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    model = build_backbone(checkpoint_config())
    state = load_file(hf_hub_download(MODEL_REPO, "model.safetensors", revision=MODEL_REVISION))
    model.load_state_dict({k.removeprefix("backbone."): v for k, v in state.items()})  # strict
    return model.to(device).eval()


def load_tokenizer():
    """GPT-2 BPE tokenizer (fast), at TOKENIZER_REVISION."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(TOKENIZER_REPO, revision=TOKENIZER_REVISION)


# ---------------------------------------------------------------------------------------------
# Data and orders
# ---------------------------------------------------------------------------------------------

def wikitext_passages(tokenizer, n: int, length: int, min_words: int, seed: int) -> list[list[int]]:
    """n token sequences of exactly `length` tokens from the WikiText-103 validation split.

    Keeps the lines ("paragraphs") with more than `min_words` whitespace-separated words, shuffles
    them with np.random.RandomState(seed), and returns the first `length` GPT-2 tokens of each of
    the first n lines that have at least `length` tokens.
    """
    import pandas as pd
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(DATASET_REPO, DATASET_FILE, repo_type="dataset", revision=DATASET_REVISION)
    texts = [t for t in pd.read_parquet(path)["text"] if len(t.split()) > min_words]
    np.random.RandomState(seed).shuffle(texts)
    out = []
    for text in texts:
        ids = tokenizer.encode(text)
        if len(ids) >= length:
            out.append(ids[:length])
            if len(out) == n:
                return out
    raise ValueError(f"only {len(out)} passages of {length} tokens; asked for {n}")


def prompt_first_orders(n: int, prompt_len: int, T: int, seed: int) -> list[list[int]]:
    """n orders of [0, T): the prompt positions 0..prompt_len-1 first, then a uniform permutation
    of the rest, drawn with np.random.RandomState(seed)."""
    rng = np.random.RandomState(seed)
    head, tail = list(range(prompt_len)), list(range(prompt_len, T))
    return [head + rng.permutation(tail).tolist() for _ in range(n)]


def beam_orders(K: int, prompt_len: int, T: int, seed: int) -> list[list[int]]:
    """The K decoding orders of the diagnostic (§3.3): L2R, R2L, then K-2 random tails."""
    head, tail = list(range(prompt_len)), list(range(prompt_len, T))
    return [head + tail, head + tail[::-1]] + prompt_first_orders(K - 2, prompt_len, T, seed)


# ---------------------------------------------------------------------------------------------
# Per-order scoring and decoding. Every function reveals exactly one position per forward pass,
# at the next position of an explicit order (tests/test_mdlm.py checks this on every pass).
# ---------------------------------------------------------------------------------------------

@torch.no_grad()
def log_p_order(model, xs: torch.LongTensor, orders: torch.LongTensor, start: torch.LongTensor,
                batch_size: int) -> torch.Tensor:
    """sum_k log p(x[o_k] | x[o_<k], context): the per-order log-likelihood of each row.

    xs (N, T) targets; orders (N, K) positions revealed one per forward pass; start (N, T) the
    input before the first reveal, with MASK_ID at the positions of `orders` (all-MASK with K = T
    scores whole sequences, as in §3.3; a masked span with its context scores an infill). The
    softmax runs over the full vocabulary, [MASK] included, as in every run behind the paper.
    Rows are processed in chunks of batch_size. Returns (N,) fp32.
    """
    N, K = orders.shape
    out = torch.zeros(N, device=xs.device)
    for s in range(0, N, batch_size):
        x, order, cur = xs[s:s + batch_size], orders[s:s + batch_size], start[s:s + batch_size].clone()
        rows = torch.arange(x.size(0), device=xs.device)
        total = torch.zeros(x.size(0), device=xs.device)
        for k in range(K):
            logp = F.log_softmax(model(cur), dim=-1)                       # (b, T, V)
            pos = order[:, k]                                              # (b,)
            vals = x[rows, pos]                                            # (b,)
            total = total + logp[rows, pos, vals]
            cur[rows, pos] = vals
        out[s:s + batch_size] = total
    return out


def score_pool(model, pool: torch.LongTensor, orders: torch.LongTensor, batch_size: int) -> np.ndarray:
    """log p_sigma(c) of every candidate under every order, whole sequences from all-MASK.

    pool (C, T), orders (S, T) -> (C, S). The C*S (candidate, order) pairs are flattened
    candidate-major and scored in chunks of batch_size rows.
    """
    C, T = pool.shape
    S = orders.shape[0]
    xs = pool.unsqueeze(1).expand(C, S, T).reshape(-1, T)                  # (C*S, T)
    sg = orders.unsqueeze(0).expand(C, S, T).reshape(-1, T)                # (C*S, T)
    lp = log_p_order(model, xs, sg, torch.full_like(xs, MASK_ID), batch_size)
    return lp.view(C, S).cpu().numpy()


@torch.no_grad()
def beam_search(model, prompt: list[int], sigma: list[int], T: int, beam_width: int) -> tuple[list[int], float]:
    """Per-order beam search (App. "Per-order beam search", Algorithm 3) for one (prompt, order).

    The prompt fills positions 0..L-1 and [MASK] the rest. The non-prompt positions of sigma are
    filled in sigma's order, one per forward pass of the whole beam: each beam proposes its
    beam_width most likely tokens, and the beam_width best of the resulting candidates by
    log w = sum of log p of the filled tokens survive (prompt tokens are conditioned on, not
    scored). Returns the best sequence (T,) and its log w.
    """
    device = next(model.parameters()).device
    L = len(prompt)
    beams = torch.full((1, T), MASK_ID, dtype=torch.long, device=device)   # (B, T), B = 1 at the start
    beams[0, :L] = torch.tensor(prompt, device=device)
    log_w = torch.zeros(1, device=device)                                  # (B,)
    for pos in sigma:
        if pos < L:
            continue
        logp = F.log_softmax(model(beams)[:, pos, :], dim=-1)              # (B, V)
        top_logp, top_tok = logp.topk(min(beam_width, logp.size(-1)), dim=-1)  # (B, k)
        cand = (log_w.unsqueeze(-1) + top_logp).reshape(-1)                # (B*k,)
        log_w, flat = cand.topk(min(beam_width, cand.numel()))             # (B',)
        parent, tok = flat // top_tok.size(1), top_tok.reshape(-1)[flat]
        beams = beams[parent].clone()
        beams[:, pos] = tok
    best = int(log_w.argmax())
    return beams[best].tolist(), float(log_w[best])


@torch.no_grad()
def ancestral_infill(model, ctx: torch.LongTensor, span: list[int], n: int, generator: torch.Generator,
                     batch_size: int = 64) -> torch.LongTensor:
    """n ancestral samples of the masked span: ctx (T,) holds MASK_ID at `span`. Each sample fills
    the span in its own uniform random order, drawing each token from the model at temperature 1
    with [MASK] excluded. Returns (n, T)."""
    device = ctx.device
    span_t = torch.as_tensor(span, dtype=torch.long, device=device)
    out = torch.empty(n, ctx.numel(), dtype=torch.long, device=device)
    for s in range(0, n, batch_size):
        b = min(batch_size, n - s)
        x = ctx.unsqueeze(0).repeat(b, 1)                                  # (b, T)
        order = span_t[torch.rand(b, len(span), device=device, generator=generator).argsort(dim=1)]  # (b, K)
        rows = torch.arange(b, device=device)
        for k in range(len(span)):
            pos = order[:, k]
            logits = model(x)[rows, pos, :]                                # (b, V)
            logits[:, MASK_ID] = -float("inf")
            x[rows, pos] = torch.multinomial(F.softmax(logits, dim=-1), 1, generator=generator).squeeze(1)
        out[s:s + b] = x
    return out


@torch.no_grad()
def beam_infill(model, ctx: torch.LongTensor, width: int) -> tuple[torch.LongTensor, int]:
    """Beam search over the masked positions of ctx (T,) under the adaptive top-prob order.

    At every step each beam fills its own most confident masked position (largest max_v log p),
    proposing its `width` best tokens ([MASK] excluded); the `width` best candidates by summed
    log p survive. Returns the best beam (T,) and the number of sequence forward passes,
    1 + (K - 1) * width for K masked positions (the beam holds one sequence at the first step).
    """
    beams = ctx.unsqueeze(0).clone()                                       # (W, T), W = 1 at the start
    scores = torch.zeros(1, device=ctx.device)                             # (W,)
    n_forward = 0
    for _ in range(int((ctx == MASK_ID).sum())):
        logp = F.log_softmax(model(beams), dim=-1)                         # (W, T, V)
        n_forward += beams.size(0)
        conf = logp.max(dim=-1).values.masked_fill(beams != MASK_ID, -float("inf"))  # (W, T)
        pos = conf.argmax(dim=1)                                           # (W,)
        rows = torch.arange(beams.size(0), device=ctx.device)
        cand = logp[rows, pos, :]                                          # (W, V)
        cand[:, MASK_ID] = -float("inf")
        k = min(width, cand.size(1))
        top_logp, top_tok = cand.topk(k, dim=-1)                           # (W, k)
        total = (scores.unsqueeze(1) + top_logp).reshape(-1)               # (W*k,)
        keep = total.topk(min(width, total.numel())).indices
        parent, tok = keep // k, keep % k
        beams = beams[parent].clone()
        beams[torch.arange(beams.size(0), device=ctx.device), pos[parent]] = top_tok[parent, tok]
        scores = total[keep]
    return beams[scores.argmax()], n_forward


def span_metrics(pred, true) -> tuple[float, float, float]:
    """(exact match, position-wise token accuracy, bag-of-tokens F1) of a predicted span."""
    pred, true = np.asarray(pred), np.asarray(true)
    overlap = sum((Counter(pred.tolist()) & Counter(true.tolist())).values())
    f1 = 0.0 if overlap == 0 else 2 * overlap / (len(pred) + len(true))
    return float(np.array_equal(pred, true)), float(np.mean(pred == true)), f1


# ---------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------

def pairwise_spearman(S: np.ndarray) -> np.ndarray:
    """S (C, K) scores of C candidates under K orders -> Spearman rho of each order pair, in
    itertools.combinations order; non-finite values (constant columns) are dropped."""
    rho = np.array([spearmanr(S[:, a], S[:, b])[0] for a, b in combinations(range(S.shape[1]), 2)])
    return rho[np.isfinite(rho)]


def pairwise_hamming(seqs) -> np.ndarray:
    """Hamming distance of every pair of K sequences (K, T), in itertools.combinations order."""
    m = np.asarray(seqs)
    return np.array([int((m[a] != m[b]).sum()) for a, b in combinations(range(len(m)), 2)])


def distinct_1(tokens) -> float:
    """Fraction of distinct tokens in a sequence."""
    return len(set(tokens)) / len(tokens)


def disagreement_stats(lp: np.ndarray, delta: float) -> dict:
    """Order disagreement and pool gaps of one candidate pool, lp (C, S) with C >= 2.

    mu         (C,) S-order estimate of mu~
    eps_hat    (C,) half-range of log p_sigma over the S sampled orders: a lower bound on
               eps(c) = sup over all T! orders, hence on the eps of Eq. (3) and Prop. 3
    delta_min  closest-pair gap of mu within the pool (the Delta of Prop. 3)
    delta_top  gap between the best and second-best candidate, with the SE of the paired
               per-order differences, sd_s(lp[best, s] - lp[second, s]) / sqrt(S)
    M_pred_*   Prop. 3 at confidence delta: 8 eps^2 / Delta^2 * log(2C / delta), eps = max_c eps_hat
    """
    C, S = lp.shape
    mu = lp.mean(axis=1)
    eps_hat = 0.5 * (lp.max(axis=1) - lp.min(axis=1))
    rank = np.argsort(mu)
    delta_min = float(np.min(np.diff(mu[rank])))
    best, second = rank[-1], rank[-2]
    delta_top = float(mu[best] - mu[second])
    eps = float(eps_hat.max())
    log_term = np.log(2 * C / delta)
    return {
        "pool_size": C, "mu_mean": float(mu.mean()),
        "eps_hat_mean": float(eps_hat.mean()), "eps_hat_max": eps,
        "eps_over_absmu": float(eps_hat.mean() / abs(mu.mean())),
        "std_sigma_mean": float(lp.std(axis=1, ddof=1).mean()),
        "delta_min": delta_min, "delta_top": delta_top,
        "delta_top_se": float((lp[best] - lp[second]).std(ddof=1) / np.sqrt(S)),
        "M_pred_min": float(8 * eps**2 / delta_min**2 * log_term) if delta_min > 0 else float("inf"),
        "M_pred_top": float(8 * eps**2 / delta_top**2 * log_term) if delta_top > 0 else float("inf"),
    }
