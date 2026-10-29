"""입력 텐서 검증과 device 선택 유틸리티.

``torch`` 는 함수 호출 시점에만 import 하므로 이 모듈 자체는 torch 없이도
import 할 수 있습니다 (실제 검증 호출 시에는 torch 필요).

예외 규약
---------
- ``TypeError``  : 텐서가 아니거나 dtype 이 규약(실수 / 정수 토큰)과 다른 경우
- :class:`~clip_pytorch.common.errors.InputError` (``ValueError``) :
  차원/device 가 서로 맞지 않는 경우
- :class:`~clip_pytorch.common.errors.ConfigError` (``ValueError``) :
  device 지정값이 잘못되었거나 사용할 수 없는 경우
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple

from .errors import ConfigError, InputError, describe
from .validation import ensure_ndim

__all__ = [
    "ensure_floating_tensor",
    "ensure_same_device",
    "ensure_tensor",
    "ensure_token_tensor",
    "resolve_device",
]


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - 환경 의존
        raise ImportError(
            "텐서 검증에는 torch 가 필요합니다. `pip install -r requirements.txt`"
        ) from exc
    return torch


def ensure_tensor(name: str, value: Any, *, ndim: Optional[int] = None) -> Any:
    """``value`` 가 ``torch.Tensor`` 이고 (선택적으로) 차원 수가 맞는지 확인한다.

    Raises
    ------
    TypeError
        텐서가 아닌 경우.
    ValueError
        ``ndim`` 이 주어졌는데 차원 수가 다른 경우.
    """
    torch = _torch()
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} 는 torch.Tensor 여야 합니다. (got {describe(value)})")
    if ndim is not None:
        ensure_ndim(name, value.shape, int(ndim))
    return value


def ensure_floating_tensor(name: str, value: Any, *, ndim: Optional[int] = None) -> Any:
    """실수 dtype 의 텐서인지 확인한다 (정수/bool/complex 는 ``TypeError``)."""
    tensor = ensure_tensor(name, value, ndim=ndim)
    if not tensor.is_floating_point():
        raise TypeError(
            f"{name} 는 실수 dtype 텐서여야 합니다. "
            f"(got dtype={tensor.dtype}, shape={tuple(tensor.shape)})"
        )
    return tensor


def ensure_token_tensor(name: str, value: Any, *, ndim: Optional[int] = 2) -> Any:
    """토큰 ID 용 정수 dtype 텐서인지 확인한다.

    ``nn.Embedding`` 은 정수 토큰만 받으므로, 실수/bool/complex 텐서가 들어오면
    내부에서 알기 어려운 ``RuntimeError`` 대신 여기서 ``TypeError`` 로 알립니다.
    """
    torch = _torch()
    tensor = ensure_tensor(name, value, ndim=ndim)
    if tensor.is_floating_point() or tensor.is_complex() or tensor.dtype == torch.bool:
        raise TypeError(
            f"{name} 는 정수 토큰 ID 텐서여야 합니다. "
            f"(got dtype={tensor.dtype}, shape={tuple(tensor.shape)})"
        )
    return tensor


def ensure_same_device(*named_tensors: Tuple[str, Any]) -> Any:
    """여러 텐서가 같은 device 에 있는지 확인하고 공통 device 를 반환한다.

    Raises
    ------
    TypeError
        텐서가 아닌 값이 섞여 있는 경우.
    ValueError
        device 가 서로 다른 경우 (:class:`InputError`).
    """
    if not named_tensors:
        raise ValueError("ensure_same_device 는 최소 1개의 (name, tensor) 쌍이 필요합니다.")
    torch = _torch()

    devices: dict[str, Any] = {}
    first_name, first_tensor = named_tensors[0]
    for name, tensor in named_tensors:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} 는 torch.Tensor 여야 합니다. (got {describe(tensor)})")
        devices[name] = tensor.device

    reference = devices[first_name]
    mismatched = {name: dev for name, dev in devices.items() if dev != reference}
    if mismatched:
        detail = ", ".join(f"{name}={dev}" for name, dev in mismatched.items())
        raise InputError(
            f"텐서들이 서로 다른 device 에 있습니다. ({first_name}={reference}, {detail})"
        )
    return reference


def resolve_device(spec: Any = None, *, name: str = "device") -> Any:
    """device 지정값을 ``torch.device`` 로 정규화한다.

    Parameters
    ----------
    spec:
        ``None`` 또는 ``"auto"`` 이면 CUDA 사용 가능 시 CUDA, 아니면 CPU.
        ``"cpu"`` / ``"cuda"`` / ``"cuda:0"`` 문자열 또는 ``torch.device`` 를 허용한다.
    name:
        오류 메시지에 사용할 인자 이름.

    Raises
    ------
    TypeError
        ``None``/``str``/``torch.device`` 가 아닌 경우.
    ValueError
        해석할 수 없거나 사용할 수 없는 device 인 경우 (:class:`ConfigError`).
    """
    torch = _torch()

    if spec is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if isinstance(spec, torch.device):
        device = spec
    elif isinstance(spec, str):
        text = spec.strip().lower()
        if not text:
            raise ConfigError(f"{name} 는 빈 문자열일 수 없습니다.")
        if text == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            try:
                device = torch.device(text)
            except (RuntimeError, ValueError, TypeError) as exc:
                raise ConfigError(f"{name} 를 해석할 수 없습니다. (got {spec!r})") from exc
    else:
        raise TypeError(
            f"{name} 는 None, str 또는 torch.device 여야 합니다. (got {describe(spec)})"
        )

    return _validate_available(device, name=name, spec=spec)


def _validate_available(device: Any, *, name: str, spec: Any) -> Any:
    """해석된 device 를 실제로 사용할 수 있는지 확인한다."""
    torch = _torch()
    if device.type == "mps":
        mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
        is_available = getattr(mps_backend, "is_available", None)
        if not callable(is_available) or not is_available():
            raise ConfigError(f"{name}={spec!r} 이지만 MPS 를 사용할 수 없습니다.")
        return device
    if device.type != "cuda":
        return device
    if not torch.cuda.is_available():
        raise ConfigError(f"{name}={spec!r} 이지만 CUDA 를 사용할 수 없습니다.")
    index = device.index
    if index is not None:
        count = torch.cuda.device_count()
        if index < 0 or index >= count:
            raise ConfigError(
                f"{name}={spec!r} 의 CUDA device index 가 범위를 벗어났습니다. "
                f"(사용 가능한 device 수: {count})"
            )
    return device


def device_names() -> Sequence[str]:  # pragma: no cover - 진단용
    """사용 가능한 device 이름 목록을 반환한다 (진단/로그 용)."""
    torch = _torch()
    names = ["cpu"]
    if torch.cuda.is_available():
        names.extend(f"cuda:{index}" for index in range(torch.cuda.device_count()))
    return names
