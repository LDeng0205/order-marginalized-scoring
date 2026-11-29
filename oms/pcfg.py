"""Topic-mixture PCFG: data, exact data mode, MDM training loss, and order-scoring helpers.

The grammar (App. "PCFG construction"): T = 24 positions forming six DET ADJ N V "sentences".
A topic z is drawn from a near-uniform prior over Z = 16 topics; given z, every position is drawn
independently from a per-(slot type, topic) categorical. Hence p(x) = sum_z prior_z prod_t q_z(x_t)
is available in closed form.

    sample, make_splits            data: 40k train / 4k val (paper) + 4k test (model-fit check)
    log_prob                       exact log p(x)
    best_topic_mode, data_mode     exact data mode given a prefix: the recovery target of
                                   Fig. 1 (right) and Table 1 (Sec. 3.2, 5.1)
    subs_loss, validation_loss     training objective (the NELBO); App. "PCFG MDM training", "Training curves"
    load_model, score_under_orders log p_sigma of sequences under shared orders (Table 1, eps/Delta)
    pool_disagreement              per-pool eps, Delta and empirical M (eps/Delta table)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .models import MASK_ID, MDMTransformer, TransformerConfig
from .orders import log_p_sigma_batch
from .stats import empirical_M
from .utils import DEVICE

VOCAB_SIZE = 62  # PAD=0, MASK=1, DET=2..9, ADJ=10..25, N=26..41, V=42..61
SEQ_LEN = 24
SLOT_IDS = {"DET": list(range(2, 10)), "ADJ": list(range(10, 26)), "N": list(range(26, 42)), "V": list(range(42, 62))}
SLOT_TYPES = ["DET", "ADJ", "N", "V"] * 6
N_TOPICS = 16
_PRIOR_WEIGHTS = np.linspace(1.05, 0.95, N_TOPICS)  # mildly skewed, near uniform
TOPIC_PRIOR = _PRIOR_WEIGHTS / _PRIOR_WEIGHTS.sum()
SLOT_TEMPERATURE = {"DET": 1.50, "ADJ": 0.85, "N": 0.55, "V": 0.40}  # V is the peakiest: it carries the topic
MODEL_CFG = TransformerConfig(vocab_size=VOCAB_SIZE, seq_len=SEQ_LEN, d_model=88, n_heads=4, n_layers=2, d_ff=352)
EPS = 1e-3  # mask rate t ~ U(EPS, 1 - EPS)
M_GRID, N_RESAMPLE = (1, 2, 4, 8, 16, 32, 64), 400  # empirical_M: candidate M values, order resamples


def _softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    x = logits / temperature
    x = x - x.max()
    p = np.exp(x)
    return p / p.sum()


def _slot_tables() -> dict[str, np.ndarray]:
    """q_z(token) per slot type, shape (Z, n_tokens): tempered softmax of N(0, 1) logits, numpy seed 2027."""
    rng = np.random.default_rng(2027)
    return {slot: np.stack([_softmax(rng.standard_normal(len(SLOT_IDS[slot])), SLOT_TEMPERATURE[slot])
                            for _ in range(N_TOPICS)])
            for slot in ("DET", "ADJ", "N", "V")}  # draw order fixes the tables


SLOT_PROBS = _slot_tables()
LOG_SLOT = {s: np.log(p) for s, p in SLOT_PROBS.items()}             # (Z, n_tokens) per slot type
LOG_Q = np.full((N_TOPICS, SEQ_LEN, VOCAB_SIZE), -np.inf)             # (Z, T, V) log q_z(x_t = v)
for _pos, _slot in enumerate(SLOT_TYPES):
    LOG_Q[:, _pos, SLOT_IDS[_slot]] = LOG_SLOT[_slot]
LOG_PRIOR = np.log(TOPIC_PRIOR)


# ----------------------------------------------------------------------------- data

def sample(n: int, rng: np.random.Generator) -> np.ndarray:
    """n i.i.d. sequences (n, T) int64: a topic per sequence, then each position given the topic."""
    topics = rng.choice(N_TOPICS, size=n, p=TOPIC_PRIOR)
    out = np.empty((n, SEQ_LEN), dtype=np.int64)
    for pos, slot in enumerate(SLOT_TYPES):
        ids = np.array(SLOT_IDS[slot])
        for z in range(N_TOPICS):
            rows = topics == z
            if rows.any():
                out[rows, pos] = ids[rng.choice(len(ids), size=int(rows.sum()), p=SLOT_PROBS[slot][z])]
    return out


def make_splits(seed: int, n_train: int = 40_000, n_val: int = 4_000, n_test: int = 4_000) -> dict:
    """Train, val, test splits drawn in that order from one generator; train/val match the paper's data."""
    rng = np.random.default_rng(seed)
    return {name: torch.from_numpy(sample(n, rng))
            for name, n in (("train", n_train), ("val", n_val), ("test", n_test))}


def log_prob(x) -> np.ndarray:
    """Exact log p(x) in float64 for x of shape (..., T)."""
    x = np.asarray(x)
    flat = x.reshape(-1, SEQ_LEN)
    per_topic = np.zeros((flat.shape[0], N_TOPICS))                  # (N, Z) log prior_z + log p(x | z)
    for pos in range(SEQ_LEN):
        per_topic += LOG_Q[:, pos, flat[:, pos]].T
    per_topic += LOG_PRIOR[None, :]
    m = per_topic.max(axis=1, keepdims=True)
    return (m.squeeze(1) + np.log(np.exp(per_topic - m).sum(axis=1))).reshape(x.shape[:-1])


# ----------------------------------------------------------------------------- data mode

def best_topic_mode(prefix: list[int]) -> list[int]:
    """Among the Z per-topic modes (prefix fixed, every free position at its slot's argmax under topic
    z), the one with the highest mixture log-likelihood log p(x)."""
    cands = [list(prefix) + [SLOT_IDS[s][int(np.argmax(SLOT_PROBS[s][z]))] for s in SLOT_TYPES[len(prefix):]]
             for z in range(N_TOPICS)]
    return cands[int(np.argmax(log_prob(cands)))]


def _logsumexp(a: np.ndarray, axis: int = 0) -> np.ndarray:
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def data_mode(prefix: list[int], tol: float = 1e-9) -> tuple[list[int], bool]:
    """Exact data mode argmax_x p(x | x[:L] = prefix) by branch-and-bound.

    log p(x | prefix) = logsumexp_z(a_z + sum_{t >= L} log q_z(x_t)) + const, with a_z the log prior
    plus the prefix log-likelihood under topic z. The search starts from the incumbent
    best_topic_mode(prefix) and bounds a partial assignment by giving every unassigned position its
    per-topic maximum. Positions of the same slot type are exchangeable, so their tokens are
    enumerated in non-decreasing order. Returns the mode and whether the incumbent is optimal, i.e.
    no completion beats it by more than `tol` nats.
    """
    L = len(prefix)
    free = sorted(range(L, SEQ_LEN), key=lambda t: ("V", "N", "ADJ", "DET").index(SLOT_TYPES[t]))  # most informative first
    lq = [LOG_SLOT[SLOT_TYPES[t]] for t in free]                       # (Z, n_tokens) per free position
    a = LOG_PRIOR + LOG_Q[:, np.arange(L), np.asarray(prefix, dtype=int)].sum(axis=1)  # (Z,)
    rest = np.zeros((len(free) + 1, N_TOPICS))                          # rest[i]: bound on free[i:], (Z,)
    for i in reversed(range(len(free))):
        rest[i] = rest[i + 1] + lq[i].max(axis=1)

    incumbent = best_topic_mode(prefix)
    partial = a
    for i, t in enumerate(free):
        partial = partial + lq[i][:, SLOT_IDS[SLOT_TYPES[t]].index(incumbent[t])]
    best_value, best_choice, cur = _logsumexp(partial), None, [0] * len(free)

    def search(i: int, partial: np.ndarray, lo: int) -> None:          # partial: (Z,)
        nonlocal best_value, best_choice
        if i == len(free):
            value = _logsumexp(partial)
            if value > best_value + tol:
                best_value, best_choice = value, list(cur)
            return
        start = lo if i > 0 and SLOT_TYPES[free[i]] == SLOT_TYPES[free[i - 1]] else 0
        children = partial[:, None] + lq[i][:, start:]                  # (Z, n_children)
        bounds = _logsumexp(children + rest[i + 1][:, None], axis=0)    # (n_children,)
        for c in range(children.shape[1]):
            if bounds[c] > best_value + tol:
                cur[i] = start + c
                search(i + 1, children[:, c], start + c)

    search(0, a, 0)
    if best_choice is None:
        return incumbent, True
    mode = list(prefix) + [0] * len(free)
    for t, j in zip(free, best_choice):
        mode[t] = SLOT_IDS[SLOT_TYPES[t]][j]
    return mode, False


# ----------------------------------------------------------------------------- training objective

def subs_loss(model, x: torch.LongTensor) -> torch.Tensor:
    """Masked-diffusion NELBO used to train the PCFG MDM, mean over the batch x (B, T), in nats/seq.

    Per sequence: draw a mask rate t ~ U(EPS, 1 - EPS), mask every position independently w.p. t,
    and weight the summed cross-entropy of the masked positions by 1/t; a sequence with no masked
    position contributes 0. This is the continuous-time NELBO (linear schedule). Its expectation is
    sum_k W_k c_k, where c_k is the cross-entropy of one more position given k uniformly chosen
    revealed ones and W_k = 1 up to the EPS truncation, i.e. -mu~(x) for a denoiser without time input.
    """
    B, T = x.shape
    t = torch.rand(B, device=x.device) * (1.0 - 2 * EPS) + EPS        # (B,) mask rate
    mask = torch.rand(B, T, device=x.device) < t[:, None]               # (B, T) True = masked
    logp = F.log_softmax(model(torch.where(mask, MASK_ID, x)), dim=-1)  # (B, T, V)
    nll = ((-logp.gather(-1, x.unsqueeze(-1)).squeeze(-1)) * mask.float()).sum(dim=1)  # (B,)
    return (nll / t).mean()


@torch.no_grad()
def validation_loss(model, val: torch.LongTensor, n_mc: int = 8, batch: int = 512) -> float:
    """subs_loss on `val`, averaged over n_mc independent masking draws: an estimate of the mean -mu~(x) (nats/seq)."""
    model.eval()
    totals = []
    for _ in range(n_mc):
        total = sum(subs_loss(model, val[s:s + batch]).item() * len(val[s:s + batch])
                    for s in range(0, len(val), batch))
        totals.append(total / len(val))
    return float(np.mean(totals))


# ----------------------------------------------------------------------------- scoring

def load_model(path: str | Path, device: str = DEVICE) -> MDMTransformer:
    ckpt = torch.load(path, weights_only=True, map_location=device)
    model = MDMTransformer(TransformerConfig(**ckpt["cfg"])).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval()


@torch.no_grad()
def score_under_orders(model, seqs: torch.LongTensor, orders: torch.LongTensor, chunk: int = 8192) -> np.ndarray:
    """log p_sigma(x) for every (sequence, order) pair: seqs (N, T), orders (S, T) -> (N, S) float32.

    Pairs are flattened sequence-major and scored in chunks of `chunk` rows. The chunk size sets the
    GPU batch shape and therefore the low-order bits; 8192 matches the paper's runs.
    """
    device = next(model.parameters()).device
    N, T = seqs.shape
    S = orders.shape[0]
    xs = seqs.to(device).unsqueeze(1).expand(N, S, T).reshape(-1, T)    # (N*S, T)
    sg = orders.to(device).unsqueeze(0).expand(N, S, T).reshape(-1, T)  # (N*S, T)
    out = [log_p_sigma_batch(model, xs[s:s + chunk], sg[s:s + chunk]).cpu() for s in range(0, N * S, chunk)]
    return torch.cat(out).numpy().reshape(N, S)


def pool_disagreement(lp: np.ndarray, rng: np.random.Generator, delta: float = 0.05) -> dict:
    """Order-disagreement statistics of one candidate pool from its (C, S) per-order log-probs (nats).

    eps_half_range(c) = (max_s - min_s)/2 is a lower bound on eps(c) = sup_sigma |log p_sigma(c) - mu~(c)|;
    eps_max_dev(c) = max_s |log p_sigma_s(c) - mu^_S(c)| is the plug-in of that definition (it also
    uses the estimated mu^_S). Both are over the S sampled orders only, so they grow with S.
    delta_closest is Prop. 3's closest-pair gap; delta_top = best - second best mu^_S, with its paired
    SE over the shared orders. M_pred* is Prop. 3's sufficient M at eps = max_c eps_half_range(c).
    """
    C, S = lp.shape
    mu = lp.mean(axis=1)                                                 # (C,) mu^_S
    eps_half = 0.5 * (lp.max(axis=1) - lp.min(axis=1))                  # (C,)
    eps_pool = float(eps_half.max())
    r = {"pool_size": C, "eps_half_range_max": eps_pool, "eps_half_range_mean": float(eps_half.mean()),
         "eps_max_dev_max": float(np.abs(lp - mu[:, None]).max()),
         "std_sigma_mean": float(lp.std(axis=1, ddof=1).mean()), "mu_mean": float(mu.mean()),
         "mu_se_mean": float((lp.std(axis=1, ddof=1) / np.sqrt(S)).mean()),
         "eps_over_absmu": float(eps_half.mean() / abs(mu.mean()))}
    if C >= 2:
        second, top = np.argsort(mu)[-2:]
        d_closest, d_top = float(np.diff(np.sort(mu)).min()), float(mu[top] - mu[second])
        log_term = np.log(2 * C / delta)
        r.update(delta_closest=d_closest, delta_top=d_top,
                 delta_top_se=float((lp[top] - lp[second]).std(ddof=1) / np.sqrt(S)),
                 M_pred_closest=float(8 * eps_pool**2 / d_closest**2 * log_term) if d_closest > 0 else None,
                 M_pred_top=float(8 * eps_pool**2 / d_top**2 * log_term) if d_top > 0 else None)
    r["M_emp"], rates = empirical_M(lp, rng, delta, M_GRID, N_RESAMPLE)
    r["agreement_by_M"] = list(rates.values())                          # one rate per M in M_GRID
    return r
