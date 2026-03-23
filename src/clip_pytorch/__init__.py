"""CLIP / ResNet / Transformer 를 PyTorch 로 직접 구현한 패키지.

노트북(``CLIP.ipynb``, ``ResNet.ipynb``)은 얇은 데모로만 사용하고,
실제 모델 코드는 모두 이 패키지 안에 있습니다.

Example
-------
>>> from clip_pytorch import ResNet50
>>> model = ResNet50(num_classes=10)          # doctest: +SKIP
>>> logits = model(torch.randn(2, 3, 224, 224))  # doctest: +SKIP
"""

from __future__ import annotations

from .clip import CLIP
from .modified_resnet import AttentionPool2d, ModifiedResNet
from .resnet import (
    BasicBlock,
    Block,
    Bottleneck,
    ResNet,
    ResNet18,
    ResNet34,
    ResNet50,
    ResNet101,
    ResNet152,
    resnet18,
    resnet34,
    resnet50,
    resnet101,
    resnet152,
)
from .transformer import LayerNorm, QuickGELU, ResidualAttentionBlock, Transformer
from .vision_transformer import VisionTransformer

__version__ = "0.1.0"

__all__ = [
    # ResNet
    "BasicBlock",
    "Block",
    "Bottleneck",
    "ResNet",
    "ResNet18",
    "ResNet34",
    "ResNet50",
    "ResNet101",
    "ResNet152",
    "resnet18",
    "resnet34",
    "resnet50",
    "resnet101",
    "resnet152",
    # Transformer
    "LayerNorm",
    "QuickGELU",
    "ResidualAttentionBlock",
    "Transformer",
    # CLIP
    "AttentionPool2d",
    "ModifiedResNet",
    "VisionTransformer",
    "CLIP",
    "__version__",
]
