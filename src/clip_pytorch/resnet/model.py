"""ResNet 전체 모델 (4개 stage + global average pooling + FC)."""

from __future__ import annotations

from typing import Any, Callable, List, Optional, Sequence, Type

import torch
import torch.nn as nn

from ..common.errors import InputError
from ..common.tensor_checks import ensure_floating_tensor
from ..common.validation import ensure_bool, ensure_positive_int, ensure_stage_sizes
from .blocks import build_downsample

__all__ = ["ResNet"]


class ResNet(nn.Module):
    """ResNet 전체 모델.

    Parameters
    ----------
    block:
        :class:`BasicBlock` 또는 :class:`Bottleneck` 클래스.
    layers:
        각 stage 의 블록 개수 (정확히 4개, 예: ``[3, 4, 6, 3]``).
    num_classes:
        최종 FC 출력 차원.
    num_channels:
        입력 이미지 채널 수 (RGB=3).
    norm_layer:
        BatchNorm 대신 사용할 normalization 레이어 팩토리.
    zero_init_residual:
        ``True`` 이면 residual branch 의 마지막 BN 을 0 으로 초기화한다.
    """

    def __init__(
        self,
        block: Type[nn.Module],
        layers: Sequence[int],
        num_classes: int = 1000,
        num_channels: int = 3,
        norm_layer: Optional[Callable[[int], nn.Module]] = None,
        zero_init_residual: bool = False,
    ) -> None:
        super().__init__()

        if not isinstance(block, type):
            raise TypeError(
                f"block 은 BasicBlock/Bottleneck 같은 nn.Module 클래스여야 합니다. (got {block!r})"
            )
        self.block = block
        self.stage_sizes: List[int] = list(ensure_stage_sizes(layers))
        self.num_classes = ensure_positive_int("num_classes", num_classes)
        self.num_channels = ensure_positive_int("num_channels", num_channels)
        self.zero_init_residual = ensure_bool("zero_init_residual", zero_init_residual)
        self.in_channels = 64

        self.conv1 = nn.Conv2d(
            self.num_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, self.stage_sizes[0], norm_layer=norm_layer)
        self.layer2 = self._make_layer(
            block, 128, self.stage_sizes[1], stride=2, norm_layer=norm_layer
        )
        self.layer3 = self._make_layer(
            block, 256, self.stage_sizes[2], stride=2, norm_layer=norm_layer
        )
        self.layer4 = self._make_layer(
            block,
            512,
            self.stage_sizes[3],
            stride=2,
            norm_layer=norm_layer,
            zero_init_residual=zero_init_residual,
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, self.num_classes)

    def _make_layer(
        self,
        block: Type[nn.Module],
        planes: int,
        blocks: int,
        stride: int = 1,
        norm_layer: Optional[Callable[[int], nn.Module]] = None,
        zero_init_residual: bool = False,
    ) -> nn.Sequential:
        norm_layer = norm_layer or nn.BatchNorm2d
        out_channels = planes * block.expansion

        downsample = None
        if stride != 1 or self.in_channels != out_channels:
            downsample = build_downsample(self.in_channels, out_channels, stride, norm_layer)

        layers: List[nn.Module] = [
            self._make_block(
                block,
                self.in_channels,
                planes,
                stride=stride,
                downsample=downsample,
                norm_layer=norm_layer,
                zero_init_residual=zero_init_residual,
            )
        ]
        self.in_channels = out_channels

        for _ in range(1, blocks):
            layers.append(
                self._make_block(block, self.in_channels, planes, norm_layer=norm_layer)
            )

        return nn.Sequential(*layers)

    @staticmethod
    def _make_block(
        block: Type[nn.Module],
        in_channels: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        norm_layer: Optional[Callable[[int], nn.Module]] = None,
        zero_init_residual: bool = False,
    ) -> nn.Module:
        """block 별로 달라지는 생성자 인자 차이를 흡수한다."""
        kwargs: dict[str, Any] = {
            "stride": stride,
            "downsample": downsample,
            "norm_layer": norm_layer,
        }
        if getattr(block, "expansion", 1) != 1 and zero_init_residual:
            kwargs["zero_init_residual"] = zero_init_residual
        return block(in_channels, planes, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        ensure_floating_tensor("입력", x, ndim=4)
        if x.shape[1] != self.num_channels:
            raise InputError(
                f"입력 채널은 {self.num_channels} 이어야 합니다. (got {x.shape[1]})"
            )

        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)
