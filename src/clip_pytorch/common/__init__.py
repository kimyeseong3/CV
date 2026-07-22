"""CLIP / ResNet / Transformer 가 공유하는 공통 유틸리티.

- :mod:`~clip_pytorch.common.errors`        : 검증용 예외 타입과 메시지 컨텍스트 헬퍼 (torch 불필요)
- :mod:`~clip_pytorch.common.validation`    : 경계값 검증 헬퍼 (torch 불필요)
- :mod:`~clip_pytorch.common.config`        : 실행 설정 기본값(RunConfig)과 설정 검증 (torch 불필요)
- :mod:`~clip_pytorch.common.seed`          : 재현 가능한 난수 시드 설정 (torch/numpy 선택적)
- :mod:`~clip_pytorch.common.checkpoint`    : checkpoint 경로 검증 / state_dict 저장·불러오기
- :mod:`~clip_pytorch.common.io`            : 모듈 기준 checkpoint 저장/불러오기 통합 진입점
- :mod:`~clip_pytorch.common.tensor_checks` : 입력 텐서(dtype/차원/device) 검증과 device 선택
- :mod:`~clip_pytorch.common.masking`       : causal attention mask 생성
- :mod:`~clip_pytorch.common.similarity`    : L2 정규화 / 코사인 유사도 행렬
"""

from __future__ import annotations

from .checkpoint import (
    ensure_checkpoint_path,
    load_checkpoint_payload,
    load_model_state,
    load_state_dict,
    save_state_dict,
)
from .config import (
    DEFAULT_DEVICE_SPEC,
    DEFAULT_SEED,
    MAX_SEED,
    RunConfig,
    ensure_seed,
    normalize_device_spec,
)
from .errors import CheckpointError, ConfigError, InputError
from .io import CheckpointLoadResult, load_checkpoint, save_checkpoint
from .masking import build_causal_mask
from .seed import seed_worker, set_seed
from .similarity import cosine_similarity_matrix, normalize_l2
from .tensor_checks import (
    ensure_floating_tensor,
    ensure_same_device,
    ensure_tensor,
    ensure_token_tensor,
    resolve_device,
)
from .validation import (
    ensure_bool,
    ensure_choice,
    ensure_divisible,
    ensure_ndim,
    ensure_positive_even,
    ensure_positive_int,
    ensure_real_number,
    ensure_stage_sizes,
)

__all__ = [
    # errors
    "CheckpointError",
    "ConfigError",
    "InputError",
    # config
    "DEFAULT_DEVICE_SPEC",
    "DEFAULT_SEED",
    "MAX_SEED",
    "RunConfig",
    "ensure_seed",
    "normalize_device_spec",
    # validation (torch 불필요)
    "ensure_bool",
    "ensure_choice",
    "ensure_divisible",
    "ensure_ndim",
    "ensure_positive_even",
    "ensure_positive_int",
    "ensure_real_number",
    "ensure_stage_sizes",
    # seed
    "seed_worker",
    "set_seed",
    # checkpoint
    "ensure_checkpoint_path",
    "load_checkpoint_payload",
    "load_model_state",
    "load_state_dict",
    "save_state_dict",
    # checkpoint io
    "CheckpointLoadResult",
    "load_checkpoint",
    "save_checkpoint",
    # tensor / device
    "ensure_floating_tensor",
    "ensure_same_device",
    "ensure_tensor",
    "ensure_token_tensor",
    "resolve_device",
    # masking / similarity
    "build_causal_mask",
    "cosine_similarity_matrix",
    "normalize_l2",
]
