"""Fast CPU tests for oms.megascale (no dataset, no GPU). The ProteinMPNN tests use a tiny random
model and need StaB-ddG on STABDDG_DIR; they are skipped without it."""
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import spearmanr

from oms import megascale as ms


def test_spearman_and_enrichment():
    rng = np.random.default_rng(0)
    ddg = rng.normal(size=50)
    score = ddg + rng.normal(size=50)
    assert ms.spearman(score, ddg) == pytest.approx(spearmanr(score, ddg).statistic)
    assert ms.enrichment_at_k(ddg, ddg, 5) == pytest.approx(1.0)              # oracle ranking
    y = np.array([3.0, 1.0, 0.0, -1.0, -3.0])                                  # mean 0
    assert ms.enrichment_at_k(np.array([0, 1, 0, 0, 2.0]), y, 2) == pytest.approx((-3 + 1) / 2 / 2)
    assert ms.enrichment_at_k(np.zeros(5), y, 2) == pytest.approx(1.0)         # ties: CSV order wins
    m = ms.wt_metrics(-ddg, ddg)
    assert m["rho"] == pytest.approx(-1.0) and set(m) == {"rho", "enrich@5", "enrich@10", "enrich@20"}


def test_wild_type_filter():
    def rows(wt, seq, muts, ddg=0.5):
        return [{"WT_name": wt, "mut_type": m, "aa_seq": seq, "ddG_ML": ddg} for m in muts]
    singles = [f"A{i}G" for i in range(1, 11)]
    df = pd.DataFrame(
        rows("B.pdb", "AAAA", ["wt", "A1G:A2G", "ins3A", "A1G"])            # 1 single only -> dropped
        + rows("A.pdb", "AAAA", singles) + rows("A.pdb", "AAAAA", ["A5G"])  # wrong length ignored
        + rows("A.pdb", "AAAA", ["A3P"], ddg=np.nan)                         # no ddG_ML ignored
        + rows("C|x.pdb", "AAA", singles)                                    # no AlphaFold model
        + rows("v2_1ABC.pdb", "AAA", singles))
    wts = ms.select_wild_types(df, {"A.pdb": 4, "B.pdb": 4, "v2_1ABC.pdb": 3})
    assert [(w.name, w.seed_index, w.n_mutants, w.kind) for w in wts] == \
        [("A.pdb", 0, 10, "designed"), ("v2_1ABC.pdb", 2, 10, "variant")]    # B.pdb keeps index 1
    assert ms.wt_kind("1A32.pdb") == "natural" and ms.wt_kind("EA|run2_0290_0001.pdb") == "designed"
    assert ms.pdb_file("EA|run2_0290_0001.pdb") == "EA:run2_0290_0001.pdb"


def test_orders_and_estimator_bookkeeping():
    sig = ms.seeded_orders(7, 13, seed=5)
    assert (sig.sort(dim=1).values == torch.arange(13)).all()
    assert torch.equal(sig, ms.seeded_orders(7, 13, seed=5))                   # depends on (n, L, seed) only
    rng, N = np.random.default_rng(0), 25
    raw = {"random_sigma": rng.normal(size=N).astype(np.float32), "l2r": rng.normal(size=N).astype(np.float32),
           "top_prob": rng.normal(size=N).astype(np.float32),
           "per_mutant": rng.normal(50, 9, (20, N)).astype(np.float32),
           "shared": rng.normal(50, 9, (32, N)).astype(np.float32)}
    est = ms.estimators(raw, per_mutant_M=[8, 20], shared_M=[4, 32])
    assert set(est) == {"random_sigma", "l2r", "top_prob", "per_mutant_M8", "per_mutant_M20", "shared_M4", "shared_M32"}
    assert np.array_equal(est["per_mutant_M8"], raw["per_mutant"][:8].astype(np.float64).mean(0))   # prefix of 20
    assert np.array_equal(est["shared_M32"], raw["shared"][::-1].astype(np.float64).sum(0) / 32)   # exact sum
    summary = ms.summarize_wild_type(raw, rng.normal(size=N), [8], [4])
    assert len(summary["fixed_shared"]["rho"]) == 32


@pytest.fixture(scope="module")
def tiny_mpnn():
    try:
        mpnn = ms._mpnn_utils()
    except ImportError:
        pytest.skip("StaB-ddG not found on STABDDG_DIR")
    torch.manual_seed(0)
    model = mpnn.ProteinMPNN(num_letters=21, node_features=16, edge_features=16, hidden_dim=16,
                             num_encoder_layers=1, num_decoder_layers=2, k_neighbors=6,
                             augment_eps=0.0, dropout=0.0).eval()
    L = 10
    ca = torch.cumsum(torch.randn(L, 3) + torch.tensor([3.8, 0, 0]), 0)        # rough chain, (L, 3)
    X = (ca[:, None, :] + torch.randn(L, 4, 3) * 0.5).unsqueeze(0)            # (1, L, 4, 3)
    ones = torch.ones(1, L)
    bb = ms.Backbone(X, torch.randint(0, 20, (1, L)), ones, ones.clone(),
                     torch.arange(L).unsqueeze(0), torch.ones(1, L, dtype=torch.long))
    return model, bb


def test_one_forward_is_autoregressive_under_sigma(tiny_mpnn):
    model, bb = tiny_mpnn
    L = bb.length
    sigma = ms.seeded_orders(1, L, seed=3)                                     # (1, L)
    seqs = torch.randint(0, 20, (4, L))
    with torch.no_grad():
        lp = ms._forward(model, bb, seqs[:1], sigma)[0]                       # (L, 21)
        t = L // 2
        later = sigma[0, t + 1:]
        changed = seqs[:1].clone()
        changed[0, later] = (changed[0, later] + 1) % 20                      # edit only positions decoded after step t
        lp2 = ms._forward(model, bb, changed, sigma)[0]
    assert torch.allclose(lp[sigma[0, :t + 1]], lp2[sigma[0, :t + 1]], atol=1e-6)   # earlier conditionals unchanged
    score = ms.log_p_sigma(model, bb, seqs, sigma.repeat(4, 1), tokens_per_batch=2 * L)
    with torch.no_grad():
        ref = ms._forward(model, bb, seqs, sigma.repeat(4, 1)).gather(2, seqs.unsqueeze(-1)).sum((1, 2))
    assert np.allclose(score, ref.numpy(), atol=1e-5)


def test_confidence_order_equals_research_loop(tiny_mpnn):
    """The research "top-prob" loop passes the revealed set via chain_M, which fix_order overrides."""
    model, bb = tiny_mpnn
    L = bb.length
    identity, revealed, order = torch.arange(L).unsqueeze(0), torch.zeros(L, dtype=torch.bool), []
    with torch.no_grad():
        for _ in range(L):
            lp = model(bb.X, bb.wt_seq, bb.mask, (~revealed).float().unsqueeze(0), bb.residue_idx,
                       bb.chain_encoding, fix_order=identity, fix_backbone_noise=torch.zeros_like(bb.X))
            order.append(int(lp[0].max(-1).values.masked_fill(revealed, float("-inf")).argmax()))
            revealed[order[-1]] = True
    assert ms.confidence_order(model, bb).tolist() == order
