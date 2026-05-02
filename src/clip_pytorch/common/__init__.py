"""CLIP / ResNet / Transformer 가 공유하는 공통 유틸리티.

- :mod:`~clip_pytorch.common.validation` : 경계값 검증 헬퍼 (torch 불필요)
- :mod:`~clip_pytorch.common.masking`    : causal attention mask 생성
- :mod:`~clip_pytorch.common.similarity` : L2 정규화 / 코사인 유사도 행렬
"""

from __future__ import annotations

from .masking import build_causal_mask
from .similarity import cosine_similarity_matrix, normalize_l2
from .validation import (
    ensure_divisible,
    ensure_ndim,
    ensure_positive_even,
    ensure_positive_int,
    ensure_stage_sizes,
)

__all__ = [
    "build_causal_mask",
    "cosine_similarity_matrix",
    "normalize_l2",
    "ensure_divisible",
    "ensure_ndim",
    "ensure_positive_even",
    "ensure_positive_int",
    "ensure_stage_sizes",
]
