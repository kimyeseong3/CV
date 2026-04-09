"""ResNet 구현.

기존 ``ResNet.ipynb`` 안에 있던 클래스 정의를 그대로 옮겨온 모듈입니다.

- :class:`BasicBlock`  : ResNet-18 / ResNet-34 에 사용 (3x3 conv 두 개)
- :class:`Bottleneck`  : ResNet-50 / ResNet-101 / ResNet-152 에 사용 (1x1 -> 3x3 -> 1x1)
- :class:`ResNet`      : 4개 stage + global average pooling + FC
- ``ResNet18`` ~ ``ResNet152`` : 미리 정의된 모델 팩토리 함수

노트북이 얇은 데모로 바뀌었기 때문에 실제 연산은 모두 이 모듈에서 수행됩니다.
``Block`` 은 예전 이름을 그대로 쓸 수 있도록 남겨둔 별칭입니다.
"""

from __future__ import annotations

from typing import Any, Callable, List, Optional, Sequence, Type

import torch
import torch.nn as nn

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
]


def _build_downsample(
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
        norm_layer = norm_layer or nn.BatchNorm2d

        # 첫 번째 conv 에만 stride 를 적용하고, 두 번째 conv 는 항상 stride=1
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = norm_layer(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = norm_layer(out_channels)

        self.downsample = downsample
        self.stride = stride
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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
        if groups <= 0:
            raise ValueError(f"groups 는 1 이상이어야 합니다. (got {groups})")
        if base_width <= 0:
            raise ValueError(f"base_width 는 1 이상이어야 합니다. (got {base_width})")
        if dilation <= 0:
            raise ValueError(f"dilation 은 1 이상이어야 합니다. (got {dilation})")

        norm_layer = norm_layer or nn.BatchNorm2d
        width = int(planes * (base_width / 64.0)) * groups

        self.conv1 = nn.Conv2d(in_channels, width, kernel_size=1, stride=1, bias=False)
        self.bn1 = norm_layer(width)
        self.conv2 = nn.Conv2d(
            width,
            width,
            kernel_size=3,
            stride=stride,
            padding=dilation,
            groups=groups,
            bias=False,
            dilation=dilation,
        )
        self.bn2 = norm_layer(width)
        self.conv3 = nn.Conv2d(width, planes * self.expansion, kernel_size=1, stride=1, bias=False)
        self.bn3 = norm_layer(planes * self.expansion)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
        self.in_channels = in_channels
        self.planes = planes

        if zero_init_residual:
            # residual branch 를 0 에서 시작하도록 만들어 항등 매핑으로 출발
            nn.init.zeros_(self.bn3.weight)
            nn.init.zeros_(self.bn3.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            identity = self.downsample(identity)

        out = out + identity
        return self.relu(out)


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

        stage_sizes = list(layers)
        if len(stage_sizes) != 4:
            raise ValueError(f"layers 는 4개 stage 크기를 가져야 합니다. (got {stage_sizes!r})")
        if any(int(size) <= 0 for size in stage_sizes):
            raise ValueError(f"layers 의 각 값은 1 이상이어야 합니다. (got {stage_sizes!r})")
        if num_classes <= 0:
            raise ValueError(f"num_classes 는 1 이상이어야 합니다. (got {num_classes})")
        if num_channels <= 0:
            raise ValueError(f"num_channels 는 1 이상이어야 합니다. (got {num_channels})")

        self.block = block
        self.stage_sizes: List[int] = [int(size) for size in stage_sizes]
        self.in_channels = 64
        self.num_classes = num_classes
        self.num_channels = num_channels

        self.conv1 = nn.Conv2d(num_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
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
        self.fc = nn.Linear(512 * block.expansion, num_classes)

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
            downsample = _build_downsample(self.in_channels, out_channels, stride, norm_layer)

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


# 기존 노트북에서 쓰던 이름 유지
Block = BasicBlock


def ResNet18(num_classes: int = 1000, channels: int = 3) -> ResNet:
    """ResNet-18 (BasicBlock x [2, 2, 2, 2])."""
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes, channels)


def ResNet34(num_classes: int = 1000, channels: int = 3) -> ResNet:
    """ResNet-34 (BasicBlock x [3, 4, 6, 3])."""
    return ResNet(BasicBlock, [3, 4, 6, 3], num_classes, channels)


def ResNet50(num_classes: int = 1000, channels: int = 3) -> ResNet:
    """ResNet-50 (Bottleneck x [3, 4, 6, 3])."""
    return ResNet(Bottleneck, [3, 4, 6, 3], num_classes, channels)


def ResNet101(num_classes: int = 1000, channels: int = 3) -> ResNet:
    """ResNet-101 (Bottleneck x [3, 4, 23, 3])."""
    return ResNet(Bottleneck, [3, 4, 23, 3], num_classes, channels)


def ResNet152(num_classes: int = 1000, channels: int = 3) -> ResNet:
    """ResNet-152 (Bottleneck x [3, 8, 36, 3])."""
    return ResNet(Bottleneck, [3, 8, 36, 3], num_classes, channels)


# 소문자 별칭 (torchvision 스타일)
resnet18 = ResNet18
resnet34 = ResNet34
resnet50 = ResNet50
resnet101 = ResNet101
resnet152 = ResNet152
