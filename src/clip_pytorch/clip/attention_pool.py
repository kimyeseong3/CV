"""CLIP vision encoder 용 attention pooling.

feature map 전체를 시퀀스로 보고 attention pooling 을 수행합니다.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ..common.errors import InputError
from ..common.tensor_checks import ensure_floating_tensor
from ..common.validation import ensure_divisible, ensure_positive_int

__all__ = ["AttentionPool2d"]


class AttentionPool2d(nn.Module):
    """feature map 전체에 대해 attention pooling 을 수행한다.

    cls token(평균 pooling 결과) 을 맨 앞에 붙여 시퀀스로 만든 뒤
    multi-head self-attention 을 적용하고, cls token 위치의 출력만 반환합니다.
    """

    def __init__(
        self,
        spacial_dim: int,
        embed_dim: int,
        num_heads: int,
        output_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.spacial_dim = ensure_positive_int("spacial_dim", spacial_dim)
        self.embed_dim = ensure_positive_int("embed_dim", embed_dim)
        self.num_heads = ensure_positive_int("num_heads", num_heads)
        ensure_divisible("embed_dim", self.embed_dim, "num_heads", self.num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.output_dim = (
            self.embed_dim if output_dim is None else ensure_positive_int("output_dim", output_dim)
        )

        self.positional_embedding = nn.Parameter(
            torch.randn(self.spacial_dim ** 2 + 1, self.embed_dim) / self.embed_dim ** 0.5
        )
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.c_proj = nn.Linear(self.embed_dim, self.output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        """``(batch, C, H, W)`` -> ``(batch, output_dim)``."""
        ensure_floating_tensor("입력", x, ndim=4)
        if x.shape[1] != self.embed_dim:
            raise InputError(
                f"channel 이 embed_dim({self.embed_dim}) 과 다릅니다. (got {x.shape[1]})"
            )

        batch = x.shape[0]
        tokens = x.flatten(2).permute(2, 0, 1)  # NCHW -> (HW)NC
        if tokens.shape[0] != self.spacial_dim ** 2:
            raise InputError(
                "feature map 크기가 spacial_dim 과 맞지 않습니다. "
                f"(expected {self.spacial_dim ** 2} tokens, got {tokens.shape[0]})"
            )

        # 평균 pooling 결과를 cls token 처럼 앞에 추가 -> (HW+1)NC
        tokens = torch.cat([tokens.mean(dim=0, keepdim=True), tokens], dim=0)
        tokens = tokens + self.positional_embedding[:, None, :].to(tokens.dtype)

        seq_len, _, _ = tokens.shape
        num_heads, head_dim = self.num_heads, self.head_dim

        def split_heads(proj: nn.Linear) -> torch.Tensor:
            """(L, N, E) -> (N*H, L, D)"""
            out = proj(tokens).reshape(seq_len, batch * num_heads, head_dim)
            return out.permute(1, 0, 2)

        query = split_heads(self.q_proj)
        key = split_heads(self.k_proj)
        value = split_heads(self.v_proj)

        attn_weights = torch.softmax(query @ key.transpose(-2, -1) / head_dim ** 0.5, dim=-1)
        attended = (attn_weights @ value).permute(1, 0, 2).reshape(seq_len, batch, -1)

        pooled = self.c_proj(attended)
        return pooled[0]  # cls token 위치만 사용
