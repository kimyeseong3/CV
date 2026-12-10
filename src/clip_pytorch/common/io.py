"""checkpoint 읽기/쓰기의 단일 진입점.

:mod:`~clip_pytorch.common.checkpoint` 의 저수준 함수를 감싸서

- 모듈(``nn.Module``) 또는 ``state_dict`` 를 받아 저장하고
- 불러온 뒤 ``missing_keys`` / ``unexpected_keys`` 와 metadata 를 함께 돌려주며
- device 지정값을 ``map_location`` 으로 변환

하는 재사용 가능한 헬퍼를 제공합니다. ``torch`` 는 호출 시점에만 import 합니다.

예외 규약
--------
- ``TypeError``        : 모듈/state_dict/metadata 타입이 잘못된 경우
- ``FileNotFoundError``: 불러올 파일이 없는 경우
- :class:`CheckpointError` : payload 구조가 기대한 형식이 아닌 경우
- :class:`ConfigError`     : device 지정값을 해석할 수 없는 경우
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

from .checkpoint import (
    PathLike,
    ensure_checkpoint_path,
    load_checkpoint_payload,
    save_state_dict,
)
from .config import normalize_device_spec
from .errors import CheckpointError, describe
from .tensor_checks import resolve_device
from .validation import ensure_bool

__all__ = [
    "CheckpointLoadResult",
    "load_checkpoint",
    "save_checkpoint",
]


@dataclass(frozen=True)
class CheckpointLoadResult:
    """:func:`load_checkpoint` 결과 요약.

    Attributes
    ----------
    path:
        실제로 읽어들인 checkpoint 의 절대 경로.
    metadata:
        저장 시 함께 기록한 metadata (없으면 빈 dict).
    missing_keys:
        모델에는 있지만 checkpoint 에 없던 파라미터 이름.
    unexpected_keys:
        checkpoint 에는 있지만 모델에 없던 파라미터 이름.
    """

    path: Path
    metadata: Mapping[str, Any] = field(default_factory=dict)
    missing_keys: Tuple[str, ...] = ()
    unexpected_keys: Tuple[str, ...] = ()

    @property
    def is_exact_match(self) -> bool:
        """모든 키가 정확히 일치했는지 여부."""
        return not self.missing_keys and not self.unexpected_keys

    def to_dict(self) -> dict[str, Any]:
        """로그/metadata 기록용 ``dict`` 로 변환한다."""
        return {
            "path": str(self.path),
            "metadata": dict(self.metadata),
            "missing_keys": list(self.missing_keys),
            "unexpected_keys": list(self.unexpected_keys),
        }


def _map_location(device: Any, *, name: str = "device") -> Any:
    """device 지정값을 ``torch.load(map_location=...)`` 이 받는 값으로 변환한다."""
    if isinstance(device, str):
        normalized = normalize_device_spec(device, name=name)
        if normalized == "auto":
            # ``torch.load(map_location="auto")`` 는 해석하지 못하므로 실제 device 로 바꾼다.
            return resolve_device(normalized, name=name)
        return normalized
    if device is None:
        return None
    if hasattr(device, "type") and hasattr(device, "index"):  # torch.device duck typing
        return device
    raise TypeError(
        f"{name} 는 str 또는 torch.device 여야 합니다. (got {describe(device)})"
    )


def load_checkpoint(
    module: Any,
    path: PathLike,
    *,
    strict: bool = True,
    device: Any = None,
    map_location: Any = None,
) -> CheckpointLoadResult:
    """checkpoint 를 ``module`` 에 적재하고 결과 요약을 반환한다.

    Parameters
    ----------
    module:
        ``load_state_dict``/``state_dict`` 를 가진 ``nn.Module``.
    path:
        checkpoint 파일 경로.
    strict:
        ``module.load_state_dict`` 에 그대로 전달되는 엄격 모드 플래그.
    device:
        ``map_location`` 을 명시하지 않았을 때 사용할 device
        (``"cpu"``, ``"cuda:0"``, ``"auto"`` 또는 ``torch.device``).
    map_location:
        주어지면 ``device`` 보다 우선한다.

    Raises
    ------
    TypeError
        ``module``/``strict``/``device`` 타입이 잘못된 경우.
    FileNotFoundError
        파일이 없는 경우.
    CheckpointError
        payload 구조가 잘못된 경우 또는 ``strict=True`` 인데 키가 맞지 않는 경우
        (``module.load_state_dict`` 가 던지는 예외를 그대로 전달).
    """
    if not callable(getattr(module, "load_state_dict", None)):
        raise TypeError(f"module 은 nn.Module 이어야 합니다. (got {describe(module)})")
    strict = ensure_bool("strict", strict)
    if map_location is None:
        map_location = _map_location(device)
    elif isinstance(map_location, str):
        map_location = _map_location(map_location, name="map_location")

    # 경로 구문 검증은 load_checkpoint_payload 안에서 torch import 보다 먼저 수행되고,
    # 파일 존재 여부는 torch 로딩 이후에 확인한다.
    state, metadata = load_checkpoint_payload(path, map_location=map_location)
    source = ensure_checkpoint_path(path, name="checkpoint", must_exist=True)

    outcome = module.load_state_dict(state, strict=strict)
    missing = tuple(getattr(outcome, "missing_keys", ()) or ())
    unexpected = tuple(getattr(outcome, "unexpected_keys", ()) or ())
    return CheckpointLoadResult(
        path=source,
        metadata=metadata,
        missing_keys=missing,
        unexpected_keys=unexpected,
    )


def save_checkpoint(
    target: Any,
    path: PathLike,
    *,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    """``nn.Module`` 또는 ``state_dict`` 를 checkpoint 파일로 저장한다.

    ``module.state_dict()`` 를 호출할 수 있으면 모듈로 간주하고, 아니면
    ``dict[str, Tensor]`` 로 취급합니다.

    Returns
    -------
    Path
        실제로 저장된 절대 경로.

    Raises
    ------
    TypeError
        ``target`` 이 모듈/매핑이 아니거나 경로 타입이 잘못된 경우.
    CheckpointError
        ``state_dict``/``metadata`` 구조가 잘못된 경우.
    """
    state_dict_getter = getattr(target, "state_dict", None)
    if callable(state_dict_getter):
        state_dict = state_dict_getter()
    elif isinstance(target, Mapping):
        state_dict = target
    else:
        raise TypeError(
            "target 은 nn.Module 또는 state_dict(dict) 여야 합니다. "
            f"(got {describe(target)})"
        )

    if not isinstance(state_dict, Mapping):
        raise CheckpointError(
            "module.state_dict() 는 dict(str -> Tensor) 여야 합니다. "
            f"(got {describe(state_dict)})"
        )
    return save_state_dict(path, state_dict, metadata=metadata)
