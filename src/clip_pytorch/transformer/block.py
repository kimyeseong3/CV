"""pre-LN 구조의 Transformer block 하나 (``ResidualAttentionBlock``)."""

from __future__ import annotations

from collections import OrderedDict
from typing import Optional

import torch
import torch.nn as nn

from ..common.errors import InputError
from ..common.tensor_checks import ensure_floating_tensor, ensure_tensor
from ..common.validation import ensure_divisible, ensure_positive_int
from .layers import LayerNorm, QuickGELU

__all__ = ["ResidualAttentionBlock"]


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
        self.d_model = ensure_positive_int("d_model", d_model)
        self.n_head = ensure_positive_int("n_head", n_head)
        ensure_divisible("d_model", self.d_model, "n_head", self.n_head)
        if attn_mask is not None:
            ensure_tensor("attn_mask", attn_mask, ndim=2)
            if attn_mask.shape[0] != attn_mask.shape[1]:
                raise ValueError(
                    "attn_mask 는 (seq, seq) 정사각 행렬이어야 합니다. "
                    f"(got shape={tuple(attn_mask.shape)})"
                )

        self.attn = nn.MultiheadAttention(self.d_model, self.n_head)
        self.ln_1 = LayerNorm(self.d_model)
        self.mlp = nn.Sequential(
            OrderedDict(
                [
                    ("c_fc", nn.Linear(self.d_model, self.d_model * 4)),
                    ("gelu", QuickGELU()),
                    ("c_proj", nn.Linear(self.d_model * 4, self.d_model)),
                ]
            )
        )
        self.ln_2 = LayerNorm(self.d_model)
        self.attn_mask = attn_mask

    def attention(self, x: torch.Tensor) -> torch.Tensor:
        """Self-attention 한 번 수행하고 결과만 반환한다."""
        attn_mask = None
        if self.attn_mask is not None:
            attn_mask = self.attn_mask.to(dtype=x.dtype, device=x.device)
        out, _ = self.attn(x, x, x, need_weights=False, attn_mask=attn_mask)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        ensure_floating_tensor("입력", x, ndim=3)
        if x.shape[-1] != self.d_model:
            raise InputError(
                f"마지막 차원이 d_model({self.d_model}) 과 다릅니다. (got shape={tuple(x.shape)})"
            )
        x = x + self.attention(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x
