"""Uncertainty estimates used in the paper: bootstrap SE / CI of a mean, exact McNemar test."""
from __future__ import annotations

import numpy as np
from scipy.stats import binom


def bootstrap_means(x, n_boot: int = 10_000, seed: int = 0, clusters=None) -> np.ndarray:
    """Bootstrap distribution (n_boot,) of mean(x) for x of shape (n,).

    With `clusters` (n,) labels, whole clusters are resampled with replacement (cluster
    bootstrap), for units that share randomness, e.g. wild types that share decoding orders.
    """
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    if clusters is None:
        idx = rng.integers(0, len(x), size=(n_boot, len(x)))           # (n_boot, n)
        return x[idx].mean(axis=1)
    labels, inv = np.unique(np.asarray(clusters), return_inverse=True)
    sums = np.bincount(inv, weights=x)                                 # (n_clusters,)
    counts = np.bincount(inv).astype(float)                            # (n_clusters,)
    idx = rng.integers(0, len(labels), size=(n_boot, len(labels)))     # (n_boot, n_clusters)
    return sums[idx].sum(axis=1) / counts[idx].sum(axis=1)


def bootstrap_se(x, n_boot: int = 10_000, seed: int = 0, clusters=None) -> float:
    """Bootstrap standard error of mean(x)."""
    return float(bootstrap_means(x, n_boot, seed, clusters).std(ddof=1))


def bootstrap_ci(x, n_boot: int = 10_000, seed: int = 0, clusters=None, level: float = 0.95):
    """Percentile bootstrap CI (lo, hi) of mean(x). For a paired comparison pass x = a - b."""
    m = bootstrap_means(x, n_boot, seed, clusters)
    a = (1 - level) / 2
    return float(np.quantile(m, a)), float(np.quantile(m, 1 - a))


def bootstrap_median_se(x, n_boot: int = 10_000, seed: int = 0) -> float:
    """Bootstrap standard error of median(x); same resampling indices as `bootstrap_means`."""
    x = np.asarray(x, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(x), size=(n_boot, len(x)))   # (n_boot, n)
    return float(np.median(x[idx], axis=1).std(ddof=1))


def empirical_M(lp: np.ndarray, rng: np.random.Generator, delta: float = 0.05,
                Ms=(1, 2, 4, 8, 16, 32, 64), n_resample: int = 400) -> tuple[int | None, dict[int, float]]:
    """Smallest M in Ms whose M-order estimate of mu~ picks the reference winner w.p. >= 1 - delta (§4).

    lp (C, S): log p_sigma of C candidates under S orders. The reference winner is the argmax of the
    S-order mean; an M-order estimate averages M of the S columns drawn with replacement (so M > S
    resamples the same S orders). Returns (smallest such M, or None if no M in Ms reaches 1 - delta,
    {M: agreement rate}).
    """
    C, S = lp.shape
    if C < 2:
        return 1, {M: 1.0 for M in Ms}
    ref = lp.mean(axis=1).argmax()
    rates = {}
    for M in Ms:
        idx = rng.integers(0, S, size=(n_resample, M))                      # (R, M)
        rates[M] = float((lp[:, idx].mean(axis=2).argmax(axis=0) == ref).mean())   # lp[:, idx]: (C, R, M)
    ok = [M for M in Ms if rates[M] >= 1 - delta]
    return (min(ok) if ok else None), rates


def mcnemar_exact(correct_a, correct_b) -> dict:
    """Exact two-sided McNemar test on paired binary outcomes (n,) of methods A and B.

    Returns the discordant counts (only A correct, only B correct) and the two-sided p-value
    min(1, 2 * P[Binom(n_disc, 1/2) <= min count]).
    """
    a, b = np.asarray(correct_a, dtype=bool), np.asarray(correct_b, dtype=bool)
    assert a.shape == b.shape
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n = only_a + only_b
    p = 1.0 if n == 0 else min(1.0, 2 * float(binom.cdf(min(only_a, only_b), n, 0.5)))
    return {"only_a": only_a, "only_b": only_b, "p_two_sided": p}
