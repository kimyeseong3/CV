"""Transformer 기본 레이어 (``LayerNorm``, ``QuickGELU``)."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..common.tensor_checks import ensure_floating_tensor

__all__ = ["LayerNorm", "QuickGELU"]


class LayerNorm(nn.LayerNorm):
    """CLIP 스타일 LayerNorm.

    학습 안정성을 위해 정규화 자체는 fp32 로 수행하고,
    결과는 입력과 동일한 dtype 으로 되돌립니다.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        ensure_floating_tensor("입력", x)
        orig_dtype = x.dtype
        normalized = super().forward(x.type(torch.float32))
        return normalized.type(orig_dtype)


class QuickGELU(nn.Module):
    """CLIP 이 사용하는 GELU 근사 (sigmoid 근사)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        ensure_floating_tensor("입력", x)
        return x * torch.sigmoid(1.702 * x)
