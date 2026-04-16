"""CLIP 의 Vision Transformer encoder.

``VisionTransformer`` 는 이미지를 patch 단위로 잘라(patch embedding)
Transformer 인코더에 넣고, class token 위치의 출력을 임베딩으로 사용합니다.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .transformer import LayerNorm, Transformer

__all__ = ["VisionTransformer"]


class VisionTransformer(nn.Module):
    """CLIP Vision Transformer.

    Parameters
    ----------
    input_resolution:
        입력 이미지 한 변의 길이 (예: 224).
    patch_size:
        patch 한 변의 길이 (예: 32). ``input_resolution`` 을 나누어 떨어뜨려야 합니다.
    width:
        Transformer hidden dimension.
    layers:
        Transformer block 개수.
    heads:
        attention head 개수.
    output_dim:
        최종 출력 임베딩 차원 (CLIP 의 ``embed_dim``).
    """

    def __init__(
        self,
        input_resolution: int,
        patch_size: int,
        width: int,
        layers: int,
        heads: int,
        output_dim: int,
    ) -> None:
        super().__init__()

        if input_resolution <= 0:
            raise ValueError(f"input_resolution 은 1 이상이어야 합니다. (got {input_resolution})")
        if patch_size <= 0:
            raise ValueError(f"patch_size 는 1 이상이어야 합니다. (got {patch_size})")
        if input_resolution % patch_size != 0:
            raise ValueError(
                f"input_resolution({input_resolution}) 은 patch_size({patch_size}) 로 "
                "나누어 떨어져야 합니다."
            )

        self.input_resolution = input_resolution
        self.patch_size = patch_size
        self.output_dim = output_dim
        self.grid_size = input_resolution // patch_size

        self.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=width,
            kernel_size=patch_size,
            stride=patch_size,
            bias=False,
        )

        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(
            scale * torch.randn(self.grid_size ** 2 + 1, width)
        )
        self.ln_pre = LayerNorm(width)

        self.transformer = Transformer(width, layers, heads)

        self.ln_post = LayerNorm(width)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        """``(batch, 3, H, W)`` -> ``(batch, output_dim)``."""
        if x.ndim != 4:
            raise ValueError(f"입력은 4차원(NCHW)이어야 합니다. (got shape={tuple(x.shape)})")
        if x.shape[1] != 3:
            raise ValueError(f"입력 채널은 3이어야 합니다. (got {x.shape[1]})")
        if x.shape[-2] != self.input_resolution or x.shape[-1] != self.input_resolution:
            raise ValueError(
                f"입력 해상도는 {self.input_resolution}x{self.input_resolution} 이어야 합니다. "
                f"(got {x.shape[-2]}x{x.shape[-1]})"
            )

        # patch embedding: (batch, width, grid, grid) -> (batch, grid^2, width)
        x = self.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)

        cls_token = self.class_embedding.to(x.dtype) + torch.zeros(
            x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device
        )
        x = torch.cat([cls_token, x], dim=1)
        x = x + self.positional_embedding.to(x.dtype)
        x = self.ln_pre(x)

        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD

        x = self.ln_post(x[:, 0, :])
        if self.proj is not None:
            x = x @ self.proj
        return x
