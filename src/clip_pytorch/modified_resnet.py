"""CLIP 의 vision encoder 로 쓰이는 Modified ResNet.

원래 CLIP 코드의 ``ModifiedResNet`` + ``AttentionPool2d`` 를 옮긴 것입니다.

- stem 이 7x7 conv 대신 3x3 conv 3개 + AvgPool 로 구성됩니다.
- global average pooling 대신 attention pooling 을 사용합니다.
- ``CLIP.initialize_parameters`` 가 ``layer1~4`` 의 ``bn3.weight`` 를 0 으로 초기화하고
  ``attnpool.q_proj/k_proj/v_proj/c_proj`` 를 사용하므로 이름 규약을 유지합니다.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .resnet import Bottleneck

__all__ = ["AttentionPool2d", "ModifiedResNet"]


class AttentionPool2d(nn.Module):
    """feature map 전체에 대해 attention pooling 을 수행한다.

    cls token(평균 pooling 결과) 을 맨 앞에 붙여 시퀀스로 만든 뒤
    multi-head self-attention 을 적용하고, cls token 위치의 출력만 반환합니다.
    """

    def __init__(
        self,
        spacial_dim: int,
        embed_dim: int,
        num_heads: int,
        output_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        if spacial_dim <= 0:
            raise ValueError(f"spacial_dim 은 1 이상이어야 합니다. (got {spacial_dim})")
        if embed_dim <= 0:
            raise ValueError(f"embed_dim 은 1 이상이어야 합니다. (got {embed_dim})")
        if num_heads <= 0:
            raise ValueError(f"num_heads 는 1 이상이어야 합니다. (got {num_heads})")
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim({embed_dim}) 은 num_heads({num_heads}) 로 나누어 떨어져야 합니다."
            )

        self.spacial_dim = spacial_dim
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.positional_embedding = nn.Parameter(
            torch.randn(spacial_dim ** 2 + 1, embed_dim) / embed_dim ** 0.5
        )
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.c_proj = nn.Linear(embed_dim, output_dim or embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        """``(batch, C, H, W)`` -> ``(batch, output_dim)``."""
        if x.ndim != 4:
            raise ValueError(f"입력은 4차원(NCHW)이어야 합니다. (got shape={tuple(x.shape)})")
        if x.shape[1] != self.embed_dim:
            raise ValueError(
                f"channel 이 embed_dim({self.embed_dim}) 과 다릅니다. (got {x.shape[1]})"
            )

        batch = x.shape[0]
        tokens = x.flatten(2).permute(2, 0, 1)  # NCHW -> (HW)NC
        if tokens.shape[0] != self.spacial_dim ** 2:
            raise ValueError(
                "feature map 크기가 spacial_dim 과 맞지 않습니다. "
                f"(expected {self.spacial_dim ** 2} tokens, got {tokens.shape[0]})"
            )

        # 평균 pooling 결과를 cls token 처럼 앞에 추가 -> (HW+1)NC
        tokens = torch.cat([tokens.mean(dim=0, keepdim=True), tokens], dim=0)
        tokens = tokens + self.positional_embedding[:, None, :].to(tokens.dtype)

        seq_len, _, _ = tokens.shape
        num_heads, head_dim = self.num_heads, self.head_dim

        def split_heads(proj: nn.Linear) -> torch.Tensor:
            """(L, N, E) -> (N*H, L, D)"""
            out = proj(tokens).reshape(seq_len, batch * num_heads, head_dim)
            return out.permute(1, 0, 2)

        query = split_heads(self.q_proj)
        key = split_heads(self.k_proj)
        value = split_heads(self.v_proj)

        attn_weights = torch.softmax(query @ key.transpose(-2, -1) / head_dim ** 0.5, dim=-1)
        attended = (attn_weights @ value).permute(1, 0, 2).reshape(seq_len, batch, -1)

        pooled = self.c_proj(attended)
        return pooled[0]  # cls token 위치만 사용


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

        stage_sizes: Tuple[int, ...] = tuple(int(size) for size in layers)
        if len(stage_sizes) != 4:
            raise ValueError(f"layers 는 4개 stage 크기를 가져야 합니다. (got {list(stage_sizes)!r})")
        if any(size <= 0 for size in stage_sizes):
            raise ValueError(f"layers 의 각 값은 1 이상이어야 합니다. (got {list(stage_sizes)!r})")
        if input_resolution <= 0:
            raise ValueError(f"input_resolution 은 1 이상이어야 합니다. (got {input_resolution})")
        if width < 2 or width % 2 != 0:
            raise ValueError(f"width 는 2 이상의 짝수여야 합니다. (got {width})")

        self.output_dim = output_dim
        self.input_resolution = input_resolution
        self.width = width
        self.stage_sizes = stage_sizes

        # ===== 3-layer stem =====
        self.conv1 = nn.Conv2d(3, width // 2, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width // 2)
        self.conv2 = nn.Conv2d(width // 2, width // 2, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width // 2)
        self.conv3 = nn.Conv2d(width // 2, width, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(width)
        self.avgpool = nn.AvgPool2d(2)
        self.relu = nn.ReLU(inplace=True)

        # ===== residual stages =====
        self._inplanes = width
        self.layer1 = self._make_layer(width, stage_sizes[0])
        self.layer2 = self._make_layer(width * 2, stage_sizes[1], stride=2)
        self.layer3 = self._make_layer(width * 4, stage_sizes[2], stride=2)
        self.layer4 = self._make_layer(width * 8, stage_sizes[3], stride=2)

        embed_dim = width * 32
        self.attnpool = AttentionPool2d(
            input_resolution // 32, embed_dim, heads, output_dim=output_dim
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
            layers.append(
                Bottleneck(self._inplanes, planes, zero_init_residual=True)
            )

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.avgpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        return self.attnpool(x)
