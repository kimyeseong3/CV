"""임베딩 정규화 / 코사인 유사도 유틸리티.

CLIP 의 contrastive logits 계산을 공통 함수로 분리한 모듈입니다.
"""

from __future__ import annotations

from typing import Optional

import torch

from .errors import ConfigError, InputError
from .tensor_checks import ensure_floating_tensor
from .validation import ensure_real_number

__all__ = ["normalize_l2", "cosine_similarity_matrix"]


def normalize_l2(x: torch.Tensor, *, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    """마지막 차원 기준 L2 정규화.

    0 벡터에서도 ``NaN`` 이 생기지 않도록 norm 을 ``eps`` 로 하한 클램프합니다.
    """
    eps = ensure_real_number("eps", eps, minimum=0.0)
    if eps == 0.0:
        raise ConfigError(f"eps 는 0 보다 커야 합니다. (got {eps})")
    ensure_floating_tensor("x", x)
    return x / x.norm(dim=dim, keepdim=True).clamp_min(eps)


def cosine_similarity_matrix(
    image_features: torch.Tensor,
    text_features: torch.Tensor,
    *,
    logit_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """두 feature 행렬의 코사인 유사도 행렬 ``(batch_img, batch_txt)`` 을 계산한다.

    Parameters
    ----------
    image_features:
        ``(batch_img, embed_dim)`` 이미지 임베딩.
    text_features:
        ``(batch_txt, embed_dim)`` 텍스트 임베딩.
    logit_scale:
        곱해줄 스케일 (CLIP 의 ``logit_scale.exp()``). ``None`` 이면 곱하지 않는다.
    """
    ensure_floating_tensor("image_features", image_features, ndim=2)
    ensure_floating_tensor("text_features", text_features, ndim=2)
    if image_features.shape[-1] != text_features.shape[-1]:
        raise InputError(
            "임베딩 차원이 서로 다릅니다. "
            f"(image={image_features.shape[-1]}, text={text_features.shape[-1]})"
        )
    if image_features.shape[0] == 0 or text_features.shape[0] == 0:
        raise InputError(
            "빈 batch 의 feature 행렬은 유사도를 계산할 수 없습니다. "
            f"(got {tuple(image_features.shape)}, {tuple(text_features.shape)})"
        )

    image_features = normalize_l2(image_features)
    text_features = normalize_l2(text_features)
    logits = image_features @ text_features.t()
    if logit_scale is not None:
        logits = logits * logit_scale
    return logits
