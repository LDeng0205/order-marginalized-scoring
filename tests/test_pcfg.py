"""Fast CPU tests for oms.pcfg (python -m pytest tests/test_pcfg.py)."""
import hashlib
import itertools

import numpy as np
import torch

from oms import pcfg
from oms.models import MASK_ID, PAD_ID, MDMTransformer, TransformerConfig
from oms.orders import log_p_sigma_batch
from oms.utils import setup


def test_splits_match_paper_data():
    """make_splits(42) reproduces the paper's train/val data bit for bit (sha256 of the int64 arrays)."""
    s = pcfg.make_splits(42)
    digest = {k: hashlib.sha256(s[k].numpy().tobytes()).hexdigest()[:16] for k in ("train", "val")}
    assert digest == {"train": "3890f76d8e8c0490", "val": "afbbaa0b125753d1"}
    assert s["test"].shape == (4000, pcfg.SEQ_LEN)
    assert np.isfinite(pcfg.log_prob(s["test"][:100].numpy())).all()     # every sample is grammatical


def test_data_mode_matches_brute_force():
    """With a length-20 prefix the 8 * 16 * 16 * 20 completions can be enumerated."""
    val = pcfg.make_splits(42)["val"]
    free = [pcfg.SLOT_IDS[s] for s in pcfg.SLOT_TYPES[20:]]
    for i in range(5):
        prefix = val[i, :20].tolist()
        cands = np.array([prefix + list(c) for c in itertools.product(*free)])   # (40960, T)
        mode, _ = pcfg.data_mode(prefix)
        assert mode == cands[pcfg.log_prob(cands).argmax()].tolist()


def test_data_mode_at_short_prefixes():
    """The exact mode is at least as likely as every per-topic mode and as many random completions."""
    val = pcfg.make_splits(42)["val"]
    rng = np.random.default_rng(0)
    for L in (0, 2, 4):
        prefix = val[0, :L].tolist()
        mode, _ = pcfg.data_mode(prefix)
        others = pcfg.sample(2000, rng)
        others[:, :L] = prefix
        assert pcfg.log_prob(np.array(mode)) >= pcfg.log_prob(others).max()
        assert pcfg.log_prob(np.array(mode)) >= pcfg.log_prob(np.array(pcfg.best_topic_mode(prefix))) - 1e-12


class UniformModel(torch.nn.Module):
    """p(x_i | anything) uniform over the 60 real tokens."""

    def forward(self, x):                                                  # (B, T) -> (B, T, V)
        logits = torch.zeros(*x.shape, pcfg.VOCAB_SIZE)
        logits[..., [PAD_ID, MASK_ID]] = -float("inf")
        return logits


def test_subs_loss_weight():
    """Loss = mean_b (#masked_b * cross-entropy) / t_b with mask rate t_b, i.e. the NELBO weight 1/t;
    a row with no masked position contributes 0."""
    B, T = 256, pcfg.SEQ_LEN
    x = pcfg.make_splits(0, n_train=B, n_val=0, n_test=0)["train"]
    torch.manual_seed(0)
    loss = pcfg.subs_loss(UniformModel(), x)
    torch.manual_seed(0)                                                   # replay the same draws
    t = torch.rand(B) * (1 - 2 * pcfg.EPS) + pcfg.EPS
    n_masked = (torch.rand(B, T) < t[:, None]).sum(1)                      # (B,)
    assert (n_masked == 0).any()                                           # the batch has rows with no mask
    expected = (n_masked * np.log(60.0) / t).mean()
    assert torch.allclose(loss, expected.float(), rtol=1e-5)


def test_loss_and_scores_shapes():
    setup(0)
    cfg = TransformerConfig(vocab_size=pcfg.VOCAB_SIZE, seq_len=pcfg.SEQ_LEN, d_model=16, n_heads=2, n_layers=1, d_ff=32)
    model = MDMTransformer(cfg)
    x = pcfg.make_splits(0, n_train=8, n_val=0, n_test=0)["train"]
    loss = pcfg.subs_loss(model, x)
    assert loss.shape == () and torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())
    orders = torch.stack([torch.randperm(pcfg.SEQ_LEN) for _ in range(3)])                  # (S=3, T)
    lp = pcfg.score_under_orders(model, x[:4], orders, chunk=5)                             # (4, 3)
    ref = log_p_sigma_batch(model, x[:4].repeat_interleave(3, 0), orders.repeat(4, 1)).view(4, 3)
    assert lp.shape == (4, 3) and np.allclose(lp, ref.numpy(), atol=1e-5)


def test_pool_disagreement():
    rng = np.random.default_rng(0)
    clear = np.stack([np.full(64, -10.0), np.full(64, -20.0)]) + rng.normal(0, 0.1, (2, 64))   # gap >> noise
    r = pcfg.pool_disagreement(clear, rng)
    assert abs(r["delta_top"] - 10.0) < 0.1 and r["eps_half_range_max"] <= r["eps_max_dev_max"]
