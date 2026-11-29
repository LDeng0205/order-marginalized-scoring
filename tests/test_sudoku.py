"""Fast CPU tests for oms.sudoku (python -m pytest tests/test_sudoku.py)."""
import numpy as np
import torch

from oms.models import MASK_ID, MDMTransformerV2, TransformerConfig
from oms.sudoku import (T, VOCAB_SIZE, ForwardCounter, adaptive_beam_search, count_solutions, generate_puzzles,
                        greedy_decode, is_exact_match, is_valid_solution, make_solved_dataset, oms_bon_decode,
                        pool_stats, subs_loss)
from oms.utils import setup

torch.set_num_threads(1)  # tiny models: intra-op threading only adds overhead (minutes on a loaded machine)


def _model():
    setup(0)
    cfg = TransformerConfig(vocab_size=VOCAB_SIZE, seq_len=T, d_model=16, n_heads=2, n_layers=1, d_ff=32)
    return ForwardCounter(MDMTransformerV2(cfg, dropout=0.0).eval())


def _puzzles(n, hints):
    return generate_puzzles(n, hints, np.random.default_rng(0))


def test_solved_grids_are_valid():
    grids = make_solved_dataset(50, np.random.default_rng(0))
    assert grids.shape == (50, T) and grids.min() >= 2 and grids.max() <= 10
    assert all(is_valid_solution(g.numpy().reshape(9, 9) - 1) for g in grids)
    bad = grids[0].numpy().reshape(9, 9) - 1
    bad[0, 0], bad[0, 1] = bad[0, 1], bad[0, 0]
    assert not is_valid_solution(bad)


def test_count_solutions():
    grid = make_solved_dataset(1, np.random.default_rng(1))[0].numpy().reshape(9, 9) - 1
    assert count_solutions(grid) == 1
    assert count_solutions(np.zeros((9, 9), np.int8), cap=2) == 2       # empty grid: capped
    conflict = np.zeros((9, 9), np.int8)
    conflict[0, 0] = conflict[0, 5] = 3
    assert count_solutions(conflict) == 0


def test_generated_puzzles_have_unique_solution():
    prompts, solutions = _puzzles(3, 28)
    for p, s in zip(prompts, solutions):
        assert len(p) == 28 and all(s.flat[i] + 1 == v for i, v in p.items())
        hint_grid = np.zeros(T, np.int8)
        hint_grid[list(p)] = [v - 1 for v in p.values()]
        assert count_solutions(hint_grid.reshape(9, 9), cap=3) == 1
        assert is_exact_match(s.reshape(-1) + 1, s) and not is_exact_match(np.full(T, 2), s)
    # prefix property: fewer puzzles from the same seed are a prefix
    assert _puzzles(2, 28)[0] == prompts[:2]


def test_subs_loss_is_finite_and_reproducible():
    model = _model().model.train()
    x = make_solved_dataset(8, np.random.default_rng(0))
    torch.manual_seed(3)
    a = subs_loss(model, x)
    torch.manual_seed(3)
    b = subs_loss(model, x)
    assert a.ndim == 0 and torch.isfinite(a) and a > 0 and torch.equal(a, b)


def test_greedy_and_beam_shapes_and_passes():
    model = _model()
    prompts, _ = _puzzles(2, 60)
    L = T - 60
    for margin in (False, True):
        model.n_rows = 0
        out = greedy_decode(model, prompts, margin=margin)
        assert model.n_rows == len(prompts) * L
        for seq, p in zip(out, prompts):
            assert len(seq) == T and MASK_ID not in seq and all(seq[i] == v for i, v in p.items())
    model.n_rows = 0
    seq = adaptive_beam_search(model, prompts[0], beam_width=4)
    assert model.n_rows == 1 + 4 * (L - 1)                                 # beam sizes 1, 4, 4, ...
    assert len(seq) == T and min(seq) >= 2 and all(seq[i] == v for i, v in prompts[0].items())


def test_oms_bon_passes_sharing_and_determinism():
    model = _model()
    prompt = _puzzles(1, 60)[0][0]
    L, N = T - 60, 8
    for proposal in ("top_prob", "random"):
        out = oms_bon_decode(model, prompt, N, [1, 2], temperature=1.5, seed=7, proposal=proposal)
        U = len(out["pool"])
        assert out["rollout_passes"] == N * L
        assert out["score_passes"] == {M: (U * M * T if U > 1 else 0) for M in (1, 2)}
        assert all(tuple(c) in out["pool"] and all(c[i] == v for i, v in prompt.items()) for c in out["choice"].values())
        # one call scoring several M == separate calls (same pools, same scoring orders)
        alone = oms_bon_decode(model, prompt, N, [2], temperature=1.5, seed=7, proposal=proposal)
        assert alone["pool"] == out["pool"] and alone["choice"][2] == out["choice"][2]
    sel = oms_bon_decode(model, prompt, N, [4], temperature=1.5, seed=7, select="argmax_log_w")
    assert sel["score_passes"] == {4: 0} and tuple(sel["choice"][4]) in sel["pool"]


def test_pool_stats_on_a_clear_and_an_ambiguous_pool():
    rng = np.random.default_rng(0)
    noise = rng.normal(0.0, 0.1, (3, 64))                                     # (C, S)
    clear = pool_stats(noise + np.array([[-10.0], [-12.0], [-14.0]]), 0.05, rng)
    assert clear["winner"] == 0 and clear["M_emp"] == 1 and abs(clear["delta_top"] - 2.0) < 0.1
    assert clear["delta_min"] <= clear["delta_top"] and clear["eps_hat_max"] <= np.abs(noise - noise.mean(1, keepdims=True)).max() + 1e-12
    tied = pool_stats(rng.normal(0.0, 1.0, (2, 64)), 0.05, rng)              # near-equal mu: hard to rank
    assert tied["M_emp"] is None or tied["M_emp"] > 1
