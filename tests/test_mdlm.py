"""Fast CPU tests for oms/mdlm.py (python -m pytest tests/test_mdlm.py). No model download: a tiny
randomly initialised MDLMBackbone stands in for the 170M checkpoint."""
import itertools

import numpy as np
import pytest
import torch

from oms import mdlm
from oms.mdlm import MASK_ID

ALLOWED = [0, 1, 2]  # tokens with finite logits in the restricted stub, so sequences can be enumerated


class Stub(torch.nn.Module):
    """Tiny MDLMBackbone; optionally restricted to ALLOWED tokens; records every forward input."""

    def __init__(self, restricted: bool, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.net = mdlm.MDLMBackbone(vocab_size=MASK_ID + 1, hidden_dim=16, n_heads=2, n_blocks=1, cond_dim=8)
        for p in self.net.parameters():
            torch.nn.init.normal_(p, std=0.5)
        self.restricted, self.inputs = restricted, []
        self.eval()

    def forward(self, x):
        self.inputs.append(x.clone())
        logits = self.net(x)
        if self.restricted:
            bias = torch.full((logits.size(-1),), -float("inf"))
            bias[ALLOWED] = 0.0
            logits = logits + bias
        return logits


def naive_log_p(model, x, order, start):
    cur, total = start.clone(), 0.0
    for pos in order:
        total += torch.log_softmax(model(cur[None]), dim=-1)[0, pos, x[pos]].item()
        cur[pos] = x[pos]
    return total


def test_orders():
    orders = mdlm.beam_orders(K=6, prompt_len=3, T=10, seed=11)
    assert all(sorted(o) == list(range(10)) and o[:3] == [0, 1, 2] for o in orders)
    assert orders[0] == list(range(10)) and orders[1] == [0, 1, 2] + list(range(9, 2, -1))
    assert orders[2:] == mdlm.prompt_first_orders(4, 3, 10, seed=11)
    assert orders != mdlm.beam_orders(K=6, prompt_len=3, T=10, seed=12)


def test_log_p_order_matches_naive_and_normalises():
    model = Stub(restricted=True)
    T = 3
    xs = torch.tensor(list(itertools.product(ALLOWED, repeat=T)))                  # all 27 sequences
    sigma = torch.tensor([2, 0, 1]).expand(len(xs), T)
    lp = mdlm.log_p_order(model, xs, sigma, torch.full_like(xs, MASK_ID), batch_size=5)
    assert abs(torch.logsumexp(lp, 0).item()) < 1e-4                             # p_sigma sums to 1
    for i in (0, 13, 26):
        assert abs(lp[i].item() - naive_log_p(model, xs[i], [2, 0, 1], torch.full((T,), MASK_ID))) < 1e-5
    # infill form: a context with a masked span, per-row span orders
    model = Stub(restricted=False)
    x = torch.randint(0, 50, (6,))
    ctx = x.clone()
    ctx[[2, 3, 4]] = MASK_ID
    orders = torch.tensor([list(p) for p in itertools.permutations([2, 3, 4])])  # (6, 3)
    lp = mdlm.log_p_order(model, x.expand(6, 6), orders, ctx.expand(6, 6), batch_size=4)
    for r in range(6):
        assert np.isclose(lp[r].item(), naive_log_p(model, x, orders[r].tolist(), ctx), rtol=1e-6)


def test_one_position_per_forward_pass():
    """Every forward pass reveals exactly one position, the next one of the explicit order."""
    T, L = 7, 2
    sigma = [0, 1, 5, 2, 6, 3, 4]
    model = Stub(restricted=False)
    x = torch.randint(0, 50, (3, T))
    orders = torch.stack([torch.randperm(T) for _ in range(3)])
    mdlm.log_p_order(model, x, orders, torch.full_like(x, MASK_ID), batch_size=3)
    assert len(model.inputs) == T
    for k, inp in enumerate(model.inputs):                                       # masked = orders[:, k:]
        expect = torch.zeros(3, T, dtype=torch.bool).scatter(1, orders[:, k:], True)
        assert torch.equal(inp == MASK_ID, expect)

    model.inputs.clear()
    mdlm.beam_search(model, [5, 7], sigma, T, beam_width=4)
    tail = [p for p in sigma if p >= L]
    assert len(model.inputs) == len(tail)
    for k, inp in enumerate(model.inputs):
        expect = torch.zeros(T, dtype=torch.bool)
        expect[tail[k:]] = True
        assert (inp == MASK_ID).eq(expect).all() and (inp[:, :L] == torch.tensor([5, 7])).all()

    for fn in (lambda ctx: mdlm.beam_infill(model, ctx, width=3),
               lambda ctx: mdlm.ancestral_infill(model, ctx, [1, 3, 4], n=5, generator=torch.Generator().manual_seed(0))):
        model.inputs.clear()
        ctx = torch.randint(0, 50, (T,))
        ctx[[1, 3, 4]] = MASK_ID
        fn(ctx)
        n_masked = [(inp == MASK_ID).sum(dim=1) for inp in model.inputs]
        assert len(model.inputs) == 3 and all((m == 3 - k).all() for k, m in enumerate(n_masked))


def test_exhaustive_beam_is_exact_argmax():
    model = Stub(restricted=True)
    T, prompt, sigma = 4, [1], [0, 3, 1, 2]
    start = torch.tensor(prompt + [MASK_ID] * (T - 1))
    seqs = torch.tensor([prompt + list(t) for t in itertools.product(ALLOWED, repeat=T - 1)])   # (27, T)
    order = torch.tensor(sigma[1:]).expand(len(seqs), T - 1)
    lp = mdlm.log_p_order(model, seqs, order, start.expand(len(seqs), T), batch_size=27)        # log w
    best, score = mdlm.beam_search(model, prompt, sigma, T, beam_width=27)
    assert best == seqs[lp.argmax()].tolist() and abs(score - lp.max().item()) < 1e-5


def test_beam_infill_cost_and_span_metrics():
    model = Stub(restricted=True)
    ctx = torch.tensor([2, MASK_ID, 1, MASK_ID, MASK_ID, 0])
    best, n_forward = mdlm.beam_infill(model, ctx, width=2)
    assert n_forward == 1 + 2 * 2 and not (best == MASK_ID).any() and best[[0, 2, 5]].tolist() == [2, 1, 0]
    assert mdlm.span_metrics([3, 4, 5], [3, 4, 5]) == (1.0, 1.0, 1.0)
    em, acc, f1 = mdlm.span_metrics([4, 3, 5], [3, 4, 5])
    assert em == 0.0 and abs(acc - 1 / 3) < 1e-12 and f1 == 1.0
    assert mdlm.span_metrics([7, 7, 8], [3, 4, 5]) == (0.0, 0.0, 0.0)


@pytest.mark.filterwarnings("ignore::scipy.stats.ConstantInputWarning")
def test_statistics():
    lp = np.array([[0.0, -1.0, -2.0, -3.0], [-1.0, -2.0, -3.0, -4.0], [-5.0, -5.0, -5.0, -5.0]])
    st = mdlm.disagreement_stats(lp, 0.05)
    assert st["eps_hat_max"] == 1.5 and st["delta_top"] == 1.0 and st["delta_min"] == 1.0
    assert st["delta_top_se"] == 0.0 and np.isclose(st["M_pred_top"], 8 * 1.5**2 * np.log(2 * 3 / 0.05))
    S = np.array([[1.0, 1.0, 3.0, 0.0], [2.0, 2.0, 2.0, 0.0], [3.0, 3.0, 1.0, 0.0]])
    rho = mdlm.pairwise_spearman(S)                                               # pairs with column 3 dropped
    assert np.allclose(rho, [1.0, -1.0, -1.0])
    assert mdlm.pairwise_hamming([[1, 2, 3], [1, 2, 4], [0, 0, 0]]).tolist() == [1, 3, 3]
    assert mdlm.distinct_1([5, 5, 5, 6]) == 0.5
