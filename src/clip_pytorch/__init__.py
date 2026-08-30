"""CLIP / ResNet / Transformer 를 PyTorch 로 직접 구현한 패키지.

모델 코드는 용도별 하위 패키지로 나뉘어 있습니다.

- :mod:`clip_pytorch.resnet`      : ResNet 계열 (``BasicBlock``, ``Bottleneck``, ``ResNet``, ``ResNet18``~``ResNet152``)
- :mod:`clip_pytorch.transformer` : CLIP text encoder 용 Transformer 계열
- :mod:`clip_pytorch.clip`        : CLIP 전체 모델과 vision encoder (``ModifiedResNet``, ``VisionTransformer``)
- :mod:`clip_pytorch.common`      : 공통 검증 / 설정 / 시드 / checkpoint / 유사도 유틸리티
- :mod:`clip_pytorch.cli`         : 노트북과 CLI 가 함께 쓰는 실행 진입점 (``python -m clip_pytorch.cli``)

노트북(``CLIP.ipynb``, ``ResNet.ipynb``)은 얇은 데모로만 사용합니다.

Example
-------
>>> from clip_pytorch import ResNet50
>>> model = ResNet50(num_classes=10)          # doctest: +SKIP
>>> logits = model(torch.randn(2, 3, 224, 224))  # doctest: +SKIP
"""

from __future__ import annotations

from .clip import CLIP, AttentionPool2d, ModifiedResNet, VisionTransformer
from .common import (
    CheckpointError,
    CheckpointLoadResult,
    ConfigError,
    InputError,
    RunConfig,
    build_causal_mask,
    cosine_similarity_matrix,
    ensure_bool,
    ensure_checkpoint_path,
    ensure_choice,
    ensure_divisible,
    ensure_floating_tensor,
    ensure_ndim,
    ensure_positive_even,
    ensure_positive_int,
    ensure_real_number,
    ensure_same_device,
    ensure_seed,
    ensure_stage_sizes,
    ensure_tensor,
    ensure_token_tensor,
    load_checkpoint,
    load_checkpoint_payload,
    load_model_state,
    load_state_dict,
    normalize_device_spec,
    normalize_l2,
    resolve_device,
    save_checkpoint,
    save_state_dict,
    seed_worker,
    set_seed,
)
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

__version__ = "0.2.0"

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
    # Common - errors
    "CheckpointError",
    "ConfigError",
    "InputError",
    # Common - config
    "RunConfig",
    "ensure_seed",
    "normalize_device_spec",
    # Common - seed
    "seed_worker",
    "set_seed",
    # Common - validation (torch 불필요)
    "ensure_bool",
    "ensure_choice",
    "ensure_divisible",
    "ensure_ndim",
    "ensure_positive_even",
    "ensure_positive_int",
    "ensure_real_number",
    "ensure_stage_sizes",
    # Common - checkpoint
    "CheckpointLoadResult",
    "ensure_checkpoint_path",
    "load_checkpoint",
    "load_checkpoint_payload",
    "load_model_state",
    "load_state_dict",
    "save_checkpoint",
    "save_state_dict",
    # Common - tensor / device
    "ensure_floating_tensor",
    "ensure_same_device",
    "ensure_tensor",
    "ensure_token_tensor",
    "resolve_device",
    # Common - masking / similarity
    "build_causal_mask",
    "cosine_similarity_matrix",
    "normalize_l2",
    "__version__",
]
