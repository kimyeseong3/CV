"""ResNet 계열 모델.

- :mod:`~clip_pytorch.resnet.blocks`  : ``BasicBlock``, ``Bottleneck``
- :mod:`~clip_pytorch.resnet.model`   : ``ResNet`` 전체 모델
- :mod:`~clip_pytorch.resnet.factory` : ``ResNet18`` ~ ``ResNet152`` 팩토리

``Block`` 은 기존 노트북에서 쓰던 이름을 그대로 쓸 수 있도록 남겨둔 별칭입니다.
"""

from __future__ import annotations

from .blocks import BasicBlock, Bottleneck, build_downsample
from .factory import (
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
from .model import ResNet

# 기존 노트북에서 쓰던 이름 유지
Block = BasicBlock

__all__ = [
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
    "build_downsample",
]
