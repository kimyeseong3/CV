"""ResNet18 ~ ResNet152 팩토리 함수와 소문자 별칭."""

from __future__ import annotations

from .blocks import BasicBlock, Bottleneck
from .model import ResNet

__all__ = [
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
]


def _resnet(block, layers, num_classes: int, channels: int) -> ResNet:
    """공통 팩토리 본체."""
    return ResNet(block, layers, num_classes=num_classes, num_channels=channels)


def ResNet18(num_classes: int = 1000, channels: int = 3) -> ResNet:
    """ResNet-18 (BasicBlock x [2, 2, 2, 2])."""
    return _resnet(BasicBlock, [2, 2, 2, 2], num_classes, channels)


def ResNet34(num_classes: int = 1000, channels: int = 3) -> ResNet:
    """ResNet-34 (BasicBlock x [3, 4, 6, 3])."""
    return _resnet(BasicBlock, [3, 4, 6, 3], num_classes, channels)


def ResNet50(num_classes: int = 1000, channels: int = 3) -> ResNet:
    """ResNet-50 (Bottleneck x [3, 4, 6, 3])."""
    return _resnet(Bottleneck, [3, 4, 6, 3], num_classes, channels)


def ResNet101(num_classes: int = 1000, channels: int = 3) -> ResNet:
    """ResNet-101 (Bottleneck x [3, 4, 23, 3])."""
    return _resnet(Bottleneck, [3, 4, 23, 3], num_classes, channels)


def ResNet152(num_classes: int = 1000, channels: int = 3) -> ResNet:
    """ResNet-152 (Bottleneck x [3, 8, 36, 3])."""
    return _resnet(Bottleneck, [3, 8, 36, 3], num_classes, channels)


# 소문자 별칭 (torchvision 스타일)
resnet18 = ResNet18
resnet34 = ResNet34
resnet50 = ResNet50
resnet101 = ResNet101
resnet152 = ResNet152
