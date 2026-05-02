"""Causal attention mask 생성 유틸리티.

CLIP text encoder 가 사용하는 상삼각 ``-inf`` 마스크를 만듭니다.
"""

from __future__ import annotations

from typing import Optional

import torch

from .validation import ensure_positive_int

__all__ = ["build_causal_mask"]


def build_causal_mask(
    length: int,
    *,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """``(length, length)`` causal attention mask 를 생성한다.

    상삼각(미래 토큰 위치)이 ``-inf`` 이므로 각 토큰은 자기 자신과
    이전 토큰만 볼 수 있습니다. ``length=4`` 이면 다음과 같습니다::

        [[  0, -inf, -inf, -inf],
         [  0,    0, -inf, -inf],
         [  0,    0,    0, -inf],
         [  0,    0,    0,    0]]
    """
    length = ensure_positive_int("length", length)
    mask = torch.empty(length, length, device=device, dtype=dtype or torch.float32)
    mask.fill_(float("-inf"))
    mask.triu_(1)  # 대각선 위쪽만 -inf 로
    return mask
