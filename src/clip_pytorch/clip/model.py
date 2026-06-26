"""CLIP 전체 모델.

구성
----
1. Image Encoder : :class:`~clip_pytorch.clip.ModifiedResNet` 또는
   :class:`~clip_pytorch.clip.VisionTransformer`
2. Text Encoder  : :class:`~clip_pytorch.transformer.Transformer` (causal mask)
3. Learnable temperature parameter (논문의 τ)

공통 검증 헬퍼(:mod:`clip_pytorch.common`)를 사용해 생성자/forward 경계값을 점검합니다.

출처: CLIP 논문 https://arxiv.org/abs/2103.00020
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from ..common.errors import ConfigError, InputError
from ..common.masking import build_causal_mask
from ..common.similarity import cosine_similarity_matrix
from ..common.tensor_checks import (
    ensure_floating_tensor,
    ensure_same_device,
    ensure_token_tensor,
)
from ..common.validation import ensure_positive_int, ensure_stage_sizes
from ..transformer import LayerNorm, Transformer
from .modified_resnet import ModifiedResNet
from .vision_transformer import VisionTransformer

__all__ = ["CLIP"]


class CLIP(nn.Module):
    """CLIP 전체 모델.

    Parameters
    ----------
    embed_dim:
        이미지/텍스트가 공유하는 임베딩 차원 (예: 512).
    image_resolution:
        입력 이미지 크기 (예: 224).
    vision_layers:
        tuple/list 이면 ModifiedResNet 의 stage 별 블록 수, int 이면 ViT 의 layer 수.
    vision_width:
        vision encoder 의 base width.
    vision_patch_size:
        ViT 의 patch 크기 (ResNet 을 쓸 때는 ``None``).
    context_length:
        텍스트 최대 토큰 길이 (예: 77).
    vocab_size:
        어휘 크기 (예: 49408).
    transformer_width:
        text Transformer 의 hidden dimension.
    transformer_heads:
        text Transformer 의 attention head 개수.
    transformer_layers:
        text Transformer 의 layer 개수.
    """

    def __init__(
        self,
        embed_dim: int,
        # ===== Vision 관련 =====
        image_resolution: int,
        vision_layers: Union[Tuple[int, int, int, int], int],
        vision_width: int,
        vision_patch_size: Optional[int],
        # ===== Text 관련 =====
        context_length: int,
        vocab_size: int,
        transformer_width: int,
        transformer_heads: int,
        transformer_layers: int,
    ) -> None:
        super().__init__()

        self.embed_dim = ensure_positive_int("embed_dim", embed_dim)
        self.image_resolution = ensure_positive_int("image_resolution", image_resolution)
        self.context_length = ensure_positive_int("context_length", context_length)
        self.vocab_size = ensure_positive_int("vocab_size", vocab_size)
        vision_width = ensure_positive_int("vision_width", vision_width)
        transformer_width = ensure_positive_int("transformer_width", transformer_width)
        transformer_heads = ensure_positive_int("transformer_heads", transformer_heads)
        transformer_layers = ensure_positive_int("transformer_layers", transformer_layers)

        # ========================================
        # Image Encoder 선택: ResNet or ViT
        # ========================================
        if isinstance(vision_layers, (tuple, list)):
            # ===== Option 1: Modified ResNet =====
            # vision_layers 가 tuple/list 이면 ResNet (예: (3, 4, 6, 3) -> ResNet-50)
            stage_sizes = ensure_stage_sizes(vision_layers)
            vision_heads = vision_width * 32 // 64  # AttentionPool 의 head 개수
            if vision_heads <= 0:
                raise ConfigError(
                    f"ResNet vision encoder 를 쓰려면 vision_width({vision_width}) 는 2 이상이어야 합니다."
                )
            self.visual: nn.Module = ModifiedResNet(
                layers=stage_sizes,
                output_dim=self.embed_dim,
                heads=vision_heads,
                input_resolution=self.image_resolution,
                width=vision_width,
            )
        else:
            # ===== Option 2: Vision Transformer =====
            # vision_layers 가 int 이면 ViT (예: 12 -> 12-layer ViT)
            vision_layers = ensure_positive_int("vision_layers", vision_layers)
            if vision_patch_size is None:
                raise ConfigError("ViT 를 사용할 때는 vision_patch_size 가 필요합니다.")
            vision_heads = vision_width // 64
            if vision_heads <= 0:
                raise ConfigError(
                    f"ViT 를 쓰려면 vision_width({vision_width}) 는 64 이상이어야 합니다."
                )
            self.visual = VisionTransformer(
                input_resolution=self.image_resolution,
                patch_size=vision_patch_size,
                width=vision_width,
                layers=vision_layers,
                heads=vision_heads,
                output_dim=self.embed_dim,
            )

        # ========================================
        # Text Encoder
        # ========================================
        # Causal attention mask: 각 토큰이 자기 자신과 이전 토큰만 볼 수 있게 제한
        self.transformer = Transformer(
            width=transformer_width,
            layers=transformer_layers,
            heads=transformer_heads,
            attn_mask=self.build_attention_mask(),
        )

        self.token_embedding = nn.Embedding(self.vocab_size, transformer_width)
        self.positional_embedding = nn.Parameter(
            torch.empty(self.context_length, transformer_width)
        )
        self.ln_final = LayerNorm(transformer_width)

        # Transformer 출력(transformer_width)을 이미지와 같은 차원(embed_dim)으로 Projection
        self.text_projection = nn.Parameter(torch.empty(transformer_width, self.embed_dim))

        # ========================================
        # Temperature Parameter (논문의 τ)
        # ========================================
        # 학습 가능한 파라미터. 초기값 log(1/0.07) ≈ 2.66
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        self.initialize_parameters()

    def initialize_parameters(self) -> None:
        """모든 파라미터를 적절한 분포로 초기화한다."""
        # ===== Embedding 초기화 =====
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.positional_embedding, std=0.01)

        # ===== Vision Encoder 초기화 =====
        if isinstance(self.visual, ModifiedResNet):
            # AttentionPool 초기화
            attnpool = self.visual.attnpool
            std = attnpool.c_proj.in_features ** -0.5
            nn.init.normal_(attnpool.q_proj.weight, std=std)
            nn.init.normal_(attnpool.k_proj.weight, std=std)
            nn.init.normal_(attnpool.v_proj.weight, std=std)
            nn.init.normal_(attnpool.c_proj.weight, std=std)

            # ResNet block 초기화: bn3.weight 를 0 으로 -> residual branch 가 identity 에서 출발
            for resnet_block in (
                self.visual.layer1,
                self.visual.layer2,
                self.visual.layer3,
                self.visual.layer4,
            ):
                for name, param in resnet_block.named_parameters():
                    if name.endswith("bn3.weight"):
                        nn.init.zeros_(param)

        # ===== Text Encoder 초기화 =====
        # Layer 가 깊어질수록 작은 std 로 초기화 (안정적인 학습)
        proj_std = (self.transformer.width ** -0.5) * ((2 * self.transformer.layers) ** -0.5)
        attn_std = self.transformer.width ** -0.5
        fc_std = (2 * self.transformer.width) ** -0.5

        for block in self.transformer.resblocks:
            nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
            nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
            nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
            nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)

        # ===== Text Projection 초기화 =====
        nn.init.normal_(self.text_projection, std=self.transformer.width ** -0.5)

    def build_attention_mask(self) -> torch.Tensor:
        """Causal attention mask (upper triangular, 상삼각이 ``-inf``) 생성.

        :func:`clip_pytorch.common.build_causal_mask` 에 위임합니다.
        """
        return build_causal_mask(self.context_length)

    @property
    def dtype(self) -> torch.dtype:
        """모델의 dtype (fp16 or fp32)."""
        return self.visual.conv1.weight.dtype

    # ========================================
    # Image Encoding
    # ========================================
    def encode_image(self, image: torch.Tensor) -> torch.Tensor:
        """이미지를 벡터로 인코딩.

        ``(batch, 3, H, W)`` -> ``(batch, embed_dim)``
        """
        ensure_floating_tensor("image", image, ndim=4)
        return self.visual(image.type(self.dtype))

    # ========================================
    # Text Encoding
    # ========================================
    def encode_text(self, text: torch.Tensor) -> torch.Tensor:
        """텍스트를 벡터로 인코딩.

        ``(batch, context_length)`` 토큰 ID -> ``(batch, embed_dim)``
        """
        ensure_token_tensor("text", text, ndim=2)
        if text.shape[1] != self.context_length:
            raise InputError(
                f"text 의 토큰 길이는 context_length({self.context_length}) 와 같아야 합니다. "
                f"(got {text.shape[1]})"
            )
        if text.numel() > 0:
            min_id = int(text.min())
            max_id = int(text.max())
            if min_id < 0 or max_id >= self.vocab_size:
                raise InputError(
                    f"토큰 ID 는 [0, {self.vocab_size}) 범위여야 합니다. "
                    f"(got [{min_id}, {max_id}])"
                )

        x = self.token_embedding(text).type(self.dtype)  # (batch, context_length, width)
        x = x + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # Causal attention 덕분에 [EoT] 토큰(= 가장 큰 토큰 ID) 에 문장 전체 정보가 압축됨
        x = x[torch.arange(x.shape[0], device=x.device), text.argmax(dim=-1)]
        return x @ self.text_projection

    # ========================================
    # Forward Pass (전체 동작)
    # ========================================
    def forward(
        self, image: torch.Tensor, text: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """CLIP 의 핵심 forward pass.

        Returns
        -------
        (logits_per_image, logits_per_text)
            각각 ``(batch, batch)`` 유사도 행렬. 학습 시 대각선이 최대가 되도록
            cross entropy loss 를 계산합니다.
        """
        ensure_floating_tensor("image", image, ndim=4)
        ensure_token_tensor("text", text, ndim=2)
        if image.shape[0] != text.shape[0]:
            raise InputError(
                "image 와 text 의 batch 크기가 다릅니다. "
                f"(image={image.shape[0]}, text={text.shape[0]})"
            )
        ensure_same_device(("image", image), ("text", text))

        image_features = self.encode_image(image)  # (batch, embed_dim)
        text_features = self.encode_text(text)  # (batch, embed_dim)

        # 단위 벡터로 정규화 -> 코사인 유사도에 learnable temperature 적용
        logits_per_image = cosine_similarity_matrix(
            image_features, text_features, logit_scale=self.logit_scale.exp()
        )
        logits_per_text = logits_per_image.t()

        return logits_per_image, logits_per_text
