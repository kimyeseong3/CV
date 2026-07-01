"""ResNet residual block 구현.

- :class:`BasicBlock` : ResNet-18 / ResNet-34 용 (3x3 conv 두 개)
- :class:`Bottleneck` : ResNet-50 / 101 / 152 용 (1x1 -> 3x3 -> 1x1)
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn as nn

from ..common.errors import ConfigError, InputError
from ..common.tensor_checks import ensure_floating_tensor
from ..common.validation import ensure_bool, ensure_divisible, ensure_positive_int

__all__ = ["BasicBlock", "Bottleneck", "build_downsample"]


def build_downsample(
    in_channels: int,
    out_channels: int,
    stride: int,
    norm_layer: Callable[[int], nn.Module],
) -> nn.Sequential:
    """shortcut 경로의 차원을 맞추기 위한 projection shortcut (1x1 conv + BN)."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
        norm_layer(out_channels),
    )


class BasicBlock(nn.Module):
    """ResNet-18 / 34 용 residual block (3x3 conv + 3x3 conv)."""

    expansion = 1

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        norm_layer: Optional[Callable[[int], nn.Module]] = None,
    ) -> None:
        super().__init__()
        self.in_channels = ensure_positive_int("in_channels", in_channels)
        self.out_channels = ensure_positive_int("out_channels", out_channels)
        self.stride = ensure_positive_int("stride", stride)
        norm_layer = norm_layer or nn.BatchNorm2d

        # 첫 번째 conv 에만 stride 를 적용하고, 두 번째 conv 는 항상 stride=1
        self.conv1 = nn.Conv2d(
            self.in_channels,
            self.out_channels,
            kernel_size=3,
            stride=self.stride,
            padding=1,
            bias=False,
        )
        self.bn1 = norm_layer(self.out_channels)
        self.conv2 = nn.Conv2d(
            self.out_channels, self.out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = norm_layer(self.out_channels)

        self.downsample = downsample
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        ensure_floating_tensor("입력", x, ndim=4)
        if x.shape[1] != self.in_channels:
            raise InputError(
                f"입력 채널이 in_channels({self.in_channels}) 와 다릅니다. (got {x.shape[1]})"
            )
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        if self.downsample is not None:
            identity = self.downsample(identity)

        out = out + identity
        return self.relu(out)


class Bottleneck(nn.Module):
    """ResNet-50 / 101 / 152 용 bottleneck block (1x1 -> 3x3 -> 1x1).

    마지막 BN 이름을 ``bn3`` 로 유지해야 CLIP 쪽 초기화 코드
    (``name.endswith("bn3.weight")``) 가 그대로 동작합니다.
    """

    expansion = 4

    def __init__(
        self,
        in_channels: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
        norm_layer: Optional[Callable[[int], nn.Module]] = None,
        zero_init_residual: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = ensure_positive_int("in_channels", in_channels)
        self.planes = ensure_positive_int("planes", planes)
        self.stride = ensure_positive_int("stride", stride)
        self.groups = ensure_positive_int("groups", groups)
        self.base_width = ensure_positive_int("base_width", base_width)
        self.dilation = ensure_positive_int("dilation", dilation)
        self.zero_init_residual = ensure_bool("zero_init_residual", zero_init_residual)
        ensure_divisible(
            "planes * base_width", self.planes * self.base_width, "64", 64
        )

        norm_layer = norm_layer or nn.BatchNorm2d
        width = int(self.planes * (self.base_width / 64.0)) * self.groups
        if width <= 0:
            raise ConfigError(
                "bottleneck 내부 채널 수가 0 이하입니다. "
                f"(planes={self.planes}, base_width={self.base_width}, groups={self.groups})"
            )

        self.conv1 = nn.Conv2d(self.in_channels, width, kernel_size=1, stride=1, bias=False)
        self.bn1 = norm_layer(width)
        self.conv2 = nn.Conv2d(
            width,
            width,
            kernel_size=3,
            stride=self.stride,
            padding=self.dilation,
            groups=self.groups,
            bias=False,
            dilation=self.dilation,
        )
        self.bn2 = norm_layer(width)
        self.conv3 = nn.Conv2d(width, self.planes * self.expansion, kernel_size=1, stride=1, bias=False)
        self.bn3 = norm_layer(self.planes * self.expansion)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

        if self.zero_init_residual:
            # residual branch 를 0 에서 시작하도록 만들어 항등 매핑으로 출발
            nn.init.zeros_(self.bn3.weight)
            nn.init.zeros_(self.bn3.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        ensure_floating_tensor("입력", x, ndim=4)
        if x.shape[1] != self.in_channels:
            raise InputError(
                f"입력 채널이 in_channels({self.in_channels}) 와 다릅니다. (got {x.shape[1]})"
            )
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            identity = self.downsample(identity)

        out = out + identity
        return self.relu(out)
