"""CLIP text encoder 용 ``Transformer`` 모델."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ..common.errors import InputError
from ..common.tensor_checks import ensure_floating_tensor, ensure_tensor
from ..common.validation import ensure_divisible, ensure_positive_int
from .block import ResidualAttentionBlock

__all__ = ["Transformer"]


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
        causal mask (:func:`~clip_pytorch.common.build_causal_mask` 로 생성) .
    """

    def __init__(
        self,
        width: int,
        layers: int,
        heads: int,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.width = ensure_positive_int("width", width)
        self.layers = ensure_positive_int("layers", layers)
        self.heads = ensure_positive_int("heads", heads)
        ensure_divisible("width", self.width, "heads", self.heads)

        self.resblocks = nn.Sequential(
            *[ResidualAttentionBlock(self.width, self.heads, attn_mask) for _ in range(self.layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        """``(sequence, batch, width)`` -> ``(sequence, batch, width)``."""
        ensure_ndim("입력", x.shape, 3)
        if x.shape[-1] != self.width:
            raise ValueError(
                f"마지막 차원이 width({self.width}) 와 다릅니다. (got shape={tuple(x.shape)})"
            )
        for block in self.resblocks:
            x = block(x)
        return x
