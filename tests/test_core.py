"""Fast CPU tests for the shared library (python -m pytest tests)."""
import itertools

import numpy as np
import torch

from oms.models import MASK_ID, MDMTransformer, MDMTransformerV2, TransformerConfig
from oms.orders import log_p_sigma_batch, mdm_map_fixed_order_beam_bulk, random_orders
from oms.stats import bootstrap_ci, bootstrap_median_se, bootstrap_se, empirical_M, mcnemar_exact
from oms.utils import setup

T, V = 4, 5  # tokens 2..4 are real; 0 = PAD and 1 = MASK are never predicted


def _model(cls):
    setup(0)
    cfg = TransformerConfig(vocab_size=V, seq_len=T, d_model=16, n_heads=2, n_layers=1, d_ff=32)
    return cls(cfg).eval()


def _naive_log_p_sigma(model, x, sigma):
    cur, lp = torch.full((1, T), MASK_ID), 0.0
    for pos in sigma:
        lp += torch.log_softmax(model(cur), -1)[0, pos, x[pos]].item()
        cur[0, pos] = x[pos]
    return lp


def test_random_orders_are_permutations():
    sig = random_orders(64, T, "cpu")
    assert sig.shape == (64, T)
    assert (sig.sort(dim=1).values == torch.arange(T)).all()


def test_log_p_sigma_matches_naive_and_normalises():
    for cls in (MDMTransformer, MDMTransformerV2):
        model = _model(cls)
        xs = torch.tensor(list(itertools.product(range(2, V), repeat=T)))      # all V'^T sequences
        sigma = torch.tensor([2, 0, 3, 1])
        lp = log_p_sigma_batch(model, xs, sigma.expand(len(xs), T).contiguous())
        assert abs(torch.logsumexp(lp, 0).item()) < 1e-5                       # p_sigma sums to 1
        for i in (0, 7, len(xs) - 1):
            assert abs(lp[i].item() - _naive_log_p_sigma(model, xs[i], sigma.tolist())) < 1e-5


def test_exhaustive_beam_is_exact_argmax():
    model = _model(MDMTransformer)
    xs = torch.tensor(list(itertools.product(range(2, V), repeat=T)))
    sigma = [3, 1, 0, 2]
    lp = log_p_sigma_batch(model, xs, torch.tensor(sigma).expand(len(xs), T).contiguous())
    seqs, scores, _ = mdm_map_fixed_order_beam_bulk(model, [sigma], T, beam_width=V ** T)
    assert seqs[0] == xs[lp.argmax()].tolist()
    assert abs(scores[0] - lp.max().item()) < 1e-5


def test_bootstrap_and_mcnemar():
    x = np.random.default_rng(0).normal(size=2000)
    assert abs(bootstrap_se(x, n_boot=2000) - x.std(ddof=1) / np.sqrt(len(x))) < 3e-3
    lo, hi = bootstrap_ci(x, n_boot=2000, clusters=np.arange(len(x)) // 4)
    assert lo < x.mean() < hi
    r = mcnemar_exact([1, 1, 1, 0, 1], [0, 0, 0, 0, 1])
    assert (r["only_a"], r["only_b"]) == (3, 0) and abs(r["p_two_sided"] - 0.25) < 1e-12
    assert bootstrap_median_se(np.ones(50)) == 0.0


def test_empirical_M():
    rng = np.random.default_rng(0)
    clear = np.stack([np.full(64, -10.0), np.full(64, -20.0)]) + rng.normal(0, 0.1, (2, 64))   # gap >> noise
    assert empirical_M(clear, rng)[0] == 1
    tie = np.array([[0.0, 1.0], [1.0, 0.0]])                                                  # exact tie in the mean
    M, rates = empirical_M(tie, rng, Ms=(1, 2))
    assert M is None and list(rates) == [1, 2]
    assert empirical_M(clear[:1], rng) == (1, {M: 1.0 for M in (1, 2, 4, 8, 16, 32, 64)})     # single candidate
