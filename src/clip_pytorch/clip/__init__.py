"""CLIP 모델과 vision encoder.

- :mod:`~clip_pytorch.clip.attention_pool`     : ``AttentionPool2d``
- :mod:`~clip_pytorch.clip.modified_resnet`    : ``ModifiedResNet`` (CLIP vision encoder)
- :mod:`~clip_pytorch.clip.vision_transformer` : ``VisionTransformer`` (CLIP vision encoder)
- :mod:`~clip_pytorch.clip.model`              : ``CLIP`` 전체 모델
"""

from __future__ import annotations

from .attention_pool import AttentionPool2d
from .model import CLIP
from .modified_resnet import ModifiedResNet
from .vision_transformer import VisionTransformer

__all__ = [
    "AttentionPool2d",
    "CLIP",
    "ModifiedResNet",
    "VisionTransformer",
]
