"""CLIP 의 vision encoder 로 쓰이는 Modified ResNet.

원래 CLIP 코드의 ``ModifiedResNet`` 을 옮긴 것입니다.

- stem 이 7x7 conv 대신 3x3 conv 3개 + AvgPool 로 구성됩니다.
- global average pooling 대신 attention pooling 을 사용합니다.
- ``CLIP.initialize_parameters`` 가 ``layer1~4`` 의 ``bn3.weight`` 를 0 으로 초기화하고
  ``attnpool.q_proj/k_proj/v_proj/c_proj`` 를 사용하므로 이름 규약을 유지합니다.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from ..common.errors import ConfigError, InputError
from ..common.tensor_checks import ensure_floating_tensor
from ..common.validation import ensure_positive_even, ensure_positive_int, ensure_stage_sizes
from ..resnet import Bottleneck
from .attention_pool import AttentionPool2d

__all__ = ["ModifiedResNet"]


class ModifiedResNet(nn.Module):
    """CLIP 전용 ResNet (3-layer stem + attention pooling).

    Parameters
    ----------
    layers:
        각 stage 의 Bottleneck 개수. 예: ``(3, 4, 6, 3)`` -> ResNet-50 계열.
    output_dim:
        최종 출력 임베딩 차원 (CLIP 의 ``embed_dim``).
    heads:
        attention pooling 의 head 개수.
    input_resolution:
        입력 이미지 한 변의 길이 (예: 224).
    width:
        stem 첫 채널 폭. 기본 64 이며, stage 마다 2배씩 커집니다.
    """

    def __init__(
        self,
        layers: Sequence[int],
        output_dim: int,
        heads: int,
        input_resolution: int = 224,
        width: int = 64,
    ) -> None:
        super().__init__()

        self.stage_sizes = ensure_stage_sizes(layers)
        self.output_dim = ensure_positive_int("output_dim", output_dim)
        self.heads = ensure_positive_int("heads", heads)
        self.input_resolution = ensure_positive_int("input_resolution", input_resolution)
        self.width = ensure_positive_even("width", width)
        if self.input_resolution % 32 != 0:
            raise ConfigError(
                f"input_resolution({self.input_resolution}) 은 32 로 나누어 떨어져야 합니다."
            )

        # ===== 3-layer stem =====
        self.conv1 = nn.Conv2d(3, self.width // 2, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(self.width // 2)
        self.conv2 = nn.Conv2d(self.width // 2, self.width // 2, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(self.width // 2)
        self.conv3 = nn.Conv2d(self.width // 2, self.width, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.width)
        self.avgpool = nn.AvgPool2d(2)
        self.relu = nn.ReLU(inplace=True)

        # ===== residual stages =====
        self._inplanes = self.width
        self.layer1 = self._make_layer(self.width, self.stage_sizes[0])
        self.layer2 = self._make_layer(self.width * 2, self.stage_sizes[1], stride=2)
        self.layer3 = self._make_layer(self.width * 4, self.stage_sizes[2], stride=2)
        self.layer4 = self._make_layer(self.width * 8, self.stage_sizes[3], stride=2)

        embed_dim = self.width * 32
        self.attnpool = AttentionPool2d(
            self.input_resolution // 32, embed_dim, self.heads, output_dim=self.output_dim
        )

    def _make_layer(self, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        out_channels = planes * Bottleneck.expansion

        downsample = None
        if stride != 1 or self._inplanes != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(self._inplanes, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

        layers = [
            Bottleneck(
                self._inplanes,
                planes,
                stride=stride,
                downsample=downsample,
                zero_init_residual=True,
            )
        ]
        self._inplanes = out_channels

        for _ in range(1, blocks):
            layers.append(Bottleneck(self._inplanes, planes, zero_init_residual=True))

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        """``(batch, 3, H, W)`` -> ``(batch, output_dim)``."""
        ensure_floating_tensor("입력", x, ndim=4)
        if x.shape[1] != 3:
            raise InputError(f"입력 채널은 3이어야 합니다. (got {x.shape[1]})")
        if x.shape[-2] != self.input_resolution or x.shape[-1] != self.input_resolution:
            raise ValueError(
                f"입력 해상도는 {self.input_resolution}x{self.input_resolution} 이어야 합니다. "
                f"(got {x.shape[-2]}x{x.shape[-1]})"
            )

        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.avgpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        return self.attnpool(x)
