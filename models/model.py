"""Shared landmark encoder plus per-language heads registered from config."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn


@dataclass
class EncoderConfig:
    in_dim: int
    max_len: int = 64
    d_model: int = 192
    n_layers: int = 4
    n_heads: int = 4
    ff_mult: int = 2
    dropout: float = 0.1


@dataclass
class HeadConfig:
    name: str  # e.g. "isl_isolated"
    type: str  # "classification" now; "ctc" and "fingerspelling" arrive in later phases
    num_classes: int


@dataclass
class ModelConfig:
    encoder: EncoderConfig
    heads: list[HeadConfig] = field(default_factory=list)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> ModelConfig:
        return ModelConfig(EncoderConfig(**d["encoder"]), [HeadConfig(**h) for h in d["heads"]])


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class RotaryAttention(nn.Module):
    def __init__(self, d: int, n_heads: int, max_len: int, dropout: float) -> None:
        super().__init__()
        self.h, self.dh = n_heads, d // n_heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        inv = 1.0 / (10000 ** (torch.arange(0, self.dh, 2).float() / self.dh))
        ang = torch.arange(max_len).float()[:, None] * inv[None]
        self.register_buffer("cos", ang.cos(), persistent=False)
        self.register_buffer("sin", ang.sin(), persistent=False)

    def forward(self, x: torch.Tensor, key_bias: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        cos, sin = self.cos[:t], self.sin[:t]  # type: ignore[index]
        q, k = _rope(q, cos, sin), _rope(k, cos, sin)
        att = (q @ k.transpose(-1, -2)) * self.dh**-0.5 + key_bias
        att = self.drop(att.softmax(-1))
        return self.out((att @ v).transpose(1, 2).reshape(b, t, d))


class Block(nn.Module):
    def __init__(self, c: EncoderConfig) -> None:
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(c.d_model), nn.LayerNorm(c.d_model)
        self.attn = RotaryAttention(c.d_model, c.n_heads, c.max_len, c.dropout)
        self.ff = nn.Sequential(
            nn.Linear(c.d_model, c.ff_mult * c.d_model),
            nn.GELU(),
            nn.Dropout(c.dropout),
            nn.Linear(c.ff_mult * c.d_model, c.d_model),
        )
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x: torch.Tensor, key_bias: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.attn(self.ln1(x), key_bias))
        return x + self.drop(self.ff(self.ln2(x)))


class Encoder(nn.Module):
    def __init__(self, c: EncoderConfig) -> None:
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(c.in_dim, c.d_model), nn.LayerNorm(c.d_model))
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.ln = nn.LayerNorm(c.d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x (B, T, F), mask (B, T) bool True = real frame -> (B, T, d)."""
        # Large negative rather than -inf so fully padded rows cannot produce NaN.
        key_bias = (~mask)[:, None, None, :].float() * -1e4
        h = self.inp(x)
        for blk in self.blocks:
            h = blk(h, key_bias)
        return self.ln(h)


class ClassificationHead(nn.Module):
    def __init__(self, d: int, n: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, n))

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.net(pooled)


class CTCHead(nn.Module):
    """Per-frame log-probabilities over blank (index 0) + n glosses, for continuous signing."""

    def __init__(self, d: int, n: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, n + 1))

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(h).log_softmax(-1)
        return out


HEAD_TYPES = {"classification": ClassificationHead, "ctc": CTCHead}


class SignModel(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = Encoder(cfg.encoder)
        self.heads = nn.ModuleDict()
        for h in cfg.heads:
            self.add_head(h)

    def add_head(self, h: HeadConfig) -> None:
        if h.type not in HEAD_TYPES:
            raise ValueError(f"unknown head type {h.type!r}; known: {sorted(HEAD_TYPES)}")
        enc = self.cfg.encoder
        self.heads[h.name] = HEAD_TYPES[h.type](enc.d_model, h.num_classes, enc.dropout)
        if h not in self.cfg.heads:
            self.cfg.heads.append(h)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, head: str) -> torch.Tensor:
        if head not in self.heads:
            raise KeyError(f"no head {head!r}; registered: {list(self.heads)}")
        out: torch.Tensor = self.heads[head](self.encoder(x, mask), mask)  # type: ignore[index]
        return out


class ExportWrapper(nn.Module):
    """One head with softmax, for ONNX export."""

    def __init__(self, model: SignModel, head: str) -> None:
        super().__init__()
        self.model, self.head = model, head

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.model(x, mask, self.head).softmax(-1)
