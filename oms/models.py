"""Bidirectional masked-diffusion transformers (MDLM "SUBS" parameterisation) for PCFG and Sudoku.

Both models read a length-T token sequence in which unrevealed positions hold MASK_ID and
return logits (B, T, V) at every position. Logits for MASK_ID and PAD_ID are -inf, so the
model never predicts them. A conditional p(x_i | x_S) is read off at a masked position i of
the input whose revealed set is S.

Every vocabulary in this repo reserves PAD_ID = 0 and MASK_ID = 1.

    MDMTransformer    post-LayerNorm, untied output head. Used for the PCFG.
    MDMTransformerV2  pre-LayerNorm, tied embeddings, dropout. Used for Sudoku.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

PAD_ID = 0
MASK_ID = 1


@dataclass
class TransformerConfig:
    vocab_size: int
    seq_len: int
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 3
    d_ff: int = 512
    dropout: float = 0.0


class TransformerBlock(nn.Module):
    """Post-LN block: x <- LN(x + Attn(x)); x <- LN(x + FF(x))."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, T, D) -> (B, T, D)
        h, _ = self.attn(x, x, x, need_weights=False)
        x = self.norm1(x + h)
        return self.norm2(x + self.ff(x))


class MDMTransformer(nn.Module):
    """Post-LN bidirectional MDM with learned positional embeddings (PCFG)."""

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, cfg.seq_len, cfg.d_model))
        nn.init.normal_(self.pos_emb, std=0.02)
        self.blocks = nn.ModuleList([TransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout)
                                     for _ in range(cfg.n_layers)])
        self.norm = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def forward(self, input_ids: torch.LongTensor) -> torch.Tensor:  # (B, T) -> (B, T, V)
        assert input_ids.shape[1] == self.cfg.seq_len
        h = self.tok_emb(input_ids) + self.pos_emb
        for blk in self.blocks:
            h = blk(h)
        logits = self.lm_head(self.norm(h))
        logits[..., MASK_ID] = -float("inf")
        logits[..., PAD_ID] = -float("inf")
        return logits


class PreNormBlock(nn.Module):
    """Pre-LN block: x <- x + Attn(LN(x)); x <- x + FF(LN(x))."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(d_ff, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, T, D) -> (B, T, D)
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop(a)
        return x + self.drop(self.ff(self.norm2(x)))


class MDMTransformerV2(nn.Module):
    """Pre-LN bidirectional MDM with tied input/output embeddings and dropout (Sudoku)."""

    def __init__(self, cfg: TransformerConfig, dropout: float = 0.1):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, cfg.seq_len, cfg.d_model))
        nn.init.normal_(self.pos_emb, std=0.02)
        self.drop_in = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([PreNormBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, dropout)
                                     for _ in range(cfg.n_layers)])
        self.norm_out = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # tied
        nn.init.normal_(self.tok_emb.weight, std=0.02)

    def forward(self, input_ids: torch.LongTensor) -> torch.Tensor:  # (B, T) -> (B, T, V)
        h = self.drop_in(self.tok_emb(input_ids) + self.pos_emb)
        for blk in self.blocks:
            h = blk(h)
        logits = self.lm_head(self.norm_out(h))
        logits[..., MASK_ID] = -float("inf")
        logits[..., PAD_ID] = -float("inf")
        return logits


def param_count(model: nn.Module) -> int:
    """Number of distinct parameters (tied weights counted once)."""
    return sum(p.numel() for p in model.parameters())
