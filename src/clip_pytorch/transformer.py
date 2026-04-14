"""Transformer (CLIP text encoder) 구현.

CLIP 논문에서 텍스트 인코더로 사용하는 pre-LN Transformer 입니다.
``CLIP.ipynb`` 안에서 참조하던 ``Transformer`` / ``LayerNorm`` 을 이 모듈로 옮겼습니다.

구성
----
- :class:`LayerNorm` : fp16 입력도 fp32 에서 정규화한 뒤 원래 dtype 으로 복원
- :class:`QuickGELU` : ``x * sigmoid(1.702 * x)`` 근사 GELU
- :class:`ResidualAttentionBlock` : pre-LN + MultiHeadAttention + MLP
- :class:`Transformer` : ``ResidualAttentionBlock`` 을 layers 개 쌓은 인코더
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Optional

import torch
import torch.nn as nn

__all__ = [
    "LayerNorm",
    "QuickGELU",
    "ResidualAttentionBlock",
    "Transformer",
]


class LayerNorm(nn.LayerNorm):
    """CLIP 스타일 LayerNorm.

    학습 안정성을 위해 정규화 자체는 fp32 로 수행하고,
    결과는 입력과 동일한 dtype 으로 되돌립니다.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        orig_dtype = x.dtype
        normalized = super().forward(x.type(torch.float32))
        return normalized.type(orig_dtype)


class QuickGELU(nn.Module):
    """CLIP 이 사용하는 GELU 근사 (sigmoid 근사)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    """pre-LN 구조의 Transformer block 하나.

    ``self.attn`` 은 ``nn.MultiheadAttention`` 을 그대로 사용하므로
    ``in_proj_weight`` / ``out_proj.weight`` 파라미터가 존재합니다.
    ``self.mlp`` 는 ``c_fc -> gelu -> c_proj`` 이름을 유지합니다.
    """

    def __init__(
        self,
        d_model: int,
        n_head: int,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model 은 1 이상이어야 합니다. (got {d_model})")
        if n_head <= 0:
            raise ValueError(f"n_head 는 1 이상이어야 합니다. (got {n_head})")
        if d_model % n_head != 0:
            raise ValueError(
                f"d_model({d_model}) 은 n_head({n_head}) 로 나누어 떨어져야 합니다."
            )

        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(
            OrderedDict(
                [
                    ("c_fc", nn.Linear(d_model, d_model * 4)),
                    ("gelu", QuickGELU()),
                    ("c_proj", nn.Linear(d_model * 4, d_model)),
                ]
            )
        )
        self.ln_2 = LayerNorm(d_model)
        self.attn_mask = attn_mask

    def attention(self, x: torch.Tensor) -> torch.Tensor:
        """Self-attention 한 번 수행하고 결과만 반환한다."""
        attn_mask = None
        if self.attn_mask is not None:
            attn_mask = self.attn_mask.to(dtype=x.dtype, device=x.device)
        out, _ = self.attn(x, x, x, need_weights=False, attn_mask=attn_mask)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        x = x + self.attention(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class Transformer(nn.Module):
    """CLIP text encoder.

    Parameters
    ----------
    width:
        hidden dimension.
    layers:
        ``ResidualAttentionBlock`` 개수.
    heads:
        attention head 개수.
    attn_mask:
        causal mask (``CLIP.build_attention_mask`` 에서 생성) .
    """

    def __init__(
        self,
        width: int,
        layers: int,
        heads: int,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        if layers <= 0:
            raise ValueError(f"layers 는 1 이상이어야 합니다. (got {layers})")

        self.width = width
        self.layers = layers
        self.heads = heads
        self.resblocks = nn.Sequential(
            *[ResidualAttentionBlock(width, heads, attn_mask) for _ in range(layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        for block in self.resblocks:
            x = block(x)
        return x
