"""checkpoint 경로 검증과 ``state_dict`` 저장/불러오기 유틸리티.

경로 검증(:func:`ensure_checkpoint_path`)은 torch 없이도 실행할 수 있고,
실제로 텐서를 읽고 쓰는 함수들은 호출 시점에만 ``torch`` 를 import 합니다.

예외 규약
---------
- ``TypeError``        : 경로 타입 / ``state_dict`` 타입이 잘못된 경우
- ``FileNotFoundError``: 경로가 존재하지 않는 경우
- :class:`~clip_pytorch.common.errors.CheckpointError` (``ValueError``) :
  파일이 디렉터리이거나, payload 구조가 기대한 형식이 아닌 경우
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Optional, Tuple, Union

from .errors import CheckpointError, describe
from .validation import ensure_bool

__all__ = [
    "ensure_checkpoint_path",
    "load_checkpoint_payload",
    "load_model_state",
    "load_state_dict",
    "save_state_dict",
]

PathLike = Union[str, "os.PathLike[str]"]

#: checkpoint payload 에서 state_dict 를 담는 기본 key
STATE_DICT_KEY = "state_dict"
#: checkpoint payload 에서 metadata 를 담는 기본 key
METADATA_KEY = "metadata"


def ensure_checkpoint_path(
    path: PathLike,
    *,
    name: str = "checkpoint",
    must_exist: bool = True,
) -> Path:
    """checkpoint 경로를 검증하고 절대 경로 ``Path`` 로 반환한다.

    Parameters
    ----------
    path:
        파일 경로 (``str`` 또는 ``os.PathLike``).
    name:
        오류 메시지에 사용할 인자 이름.
    must_exist:
        ``True`` 이면 파일이 없을 때 :class:`FileNotFoundError` 를 던진다.
        저장 용도로 호출할 때는 ``False`` 로 두어 새 파일 경로를 허용한다.

    Raises
    ------
    TypeError
        ``str``/``os.PathLike`` 가 아닌 경우.
    ValueError
        빈 경로이거나 디렉터리를 가리키는 경우.
    FileNotFoundError
        ``must_exist=True`` 인데 파일이 없는 경우.
    """
    must_exist = ensure_bool("must_exist", must_exist)
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(
            f"{name} 경로는 str 또는 os.PathLike 여야 합니다. (got {describe(path)})"
        )
    raw = os.fspath(path)
    if not isinstance(raw, str):
        raise CheckpointError(f"{name} 경로는 str 만 지원합니다. (got {describe(raw)})")
    if not raw.strip():
        raise CheckpointError(f"{name} 경로가 비어 있습니다. (got {path!r})")
    if "\x00" in raw:
        raise CheckpointError(f"{name} 경로에는 NUL 문자(\\x00)가 포함될 수 없습니다.")

    resolved = Path(raw).expanduser()
    if resolved.exists() and resolved.is_dir():
        raise CheckpointError(f"{name} 경로는 파일이어야 합니다. (got 디렉터리: {resolved})")
    if must_exist and not resolved.exists():
        raise FileNotFoundError(f"{name} 파일을 찾을 수 없습니다: {resolved}")
    return resolved.resolve()


def _torch() -> Any:
    """torch 를 지연 import 한다 (경로 검증만 쓸 때는 필요 없음)."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - 환경 의존
        raise ImportError(
            "checkpoint 를 읽고 쓰려면 torch 가 필요합니다. `pip install -r requirements.txt`"
        ) from exc
    return torch


def _validate_state_dict(state_dict: Any, *, name: str = "state_dict") -> MutableMapping[str, Any]:
    """``state_dict`` 가 비어 있지 않은 ``dict[str, Tensor]`` 인지 확인한다."""
    torch = _torch()
    if not isinstance(state_dict, Mapping):
        raise CheckpointError(
            f"{name} 는 dict(str -> Tensor) 여야 합니다. (got {describe(state_dict)})"
        )
    cleaned: MutableMapping[str, Any] = {}
    for key, value in state_dict.items():
        if not isinstance(key, str):
            raise CheckpointError(f"{name} 의 key 는 문자열이어야 합니다. (got {describe(key)})")
        if not torch.is_tensor(value):
            raise CheckpointError(
                f"{name}[{key!r}] 는 Tensor 여야 합니다. (got {describe(value)})"
            )
        cleaned[key] = value
    if not cleaned:
        raise CheckpointError(f"{name} 이 비어 있습니다.")
    return cleaned


def save_state_dict(
    path: PathLike,
    state_dict: Mapping[str, Any],
    *,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    """``state_dict`` 를 checkpoint 파일로 저장하고 실제 경로를 반환한다.

    상위 디렉터리가 없으면 만듭니다. ``metadata`` 를 주면 ``payload["metadata"]``
    로 함께 저장되어 :func:`load_state_dict` 에서는 무시되고
    ``torch.load(path)["metadata"]`` 로 읽을 수 있습니다.

    Raises
    ------
    TypeError
        경로 타입이 잘못된 경우.
    CheckpointError
        ``state_dict``/``metadata`` 구조가 잘못된 경우.
    """
    torch = _torch()
    state = _validate_state_dict(state_dict, name="state_dict")
    if metadata is not None and not isinstance(metadata, Mapping):
        raise CheckpointError(f"metadata 는 dict 여야 합니다. (got {describe(metadata)})")
    if metadata is not None and not all(isinstance(key, str) for key in metadata):
        raise CheckpointError("metadata 의 key 는 문자열이어야 합니다.")

    target = ensure_checkpoint_path(path, name="checkpoint", must_exist=False)
    target.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {STATE_DICT_KEY: dict(state)}
    if metadata is not None:
        payload[METADATA_KEY] = dict(metadata)
    torch.save(payload, target)
    return target


def load_checkpoint_payload(
    path: PathLike,
    *,
    map_location: Optional[Union[str, Any]] = None,
) -> Tuple[MutableMapping[str, Any], dict[str, Any]]:
    """checkpoint 파일을 읽어 ``(state_dict, metadata)`` 튜플로 반환한다.

    ``{"state_dict": ..., "metadata": ...}`` 형태와 state_dict 자체를 저장한
    형태를 모두 지원합니다. metadata 가 없으면 빈 ``dict`` 를 돌려줍니다.

    Raises
    ------
    TypeError
        경로 타입이 잘못된 경우.
    FileNotFoundError
        파일이 없는 경우.
    CheckpointError
        payload/state_dict/metadata 구조가 잘못된 경우.
    """
    # 경로 구문 오류(빈 경로/NUL/디렉터리/타입)는 torch 없이도 먼저 드러나게 하고,
    # 파일 존재 여부는 torch import 이후에 확인한다.
    source = ensure_checkpoint_path(path, name="checkpoint", must_exist=False)
    torch = _torch()
    source = ensure_checkpoint_path(source, name="checkpoint", must_exist=True)
    try:
        payload = torch.load(source, map_location=map_location)
    except FileNotFoundError:
        raise
    except Exception as exc:  # torch.load 가 던지는 다양한 예외를 래핑
        raise CheckpointError(
            f"checkpoint 를 읽지 못했습니다: {source} ({describe(exc)})"
        ) from exc

    metadata: dict[str, Any] = {}
    if isinstance(payload, Mapping) and STATE_DICT_KEY in payload:
        raw_metadata = payload.get(METADATA_KEY)
        if raw_metadata is not None:
            if not isinstance(raw_metadata, Mapping):
                raise CheckpointError(
                    f"checkpoint metadata 는 dict 여야 합니다. (got {describe(raw_metadata)})"
                )
            metadata = {str(key): value for key, value in raw_metadata.items()}
        payload = payload[STATE_DICT_KEY]
    return _validate_state_dict(payload, name="state_dict"), metadata


def load_state_dict(
    path: PathLike,
    *,
    map_location: Optional[Union[str, Any]] = None,
) -> MutableMapping[str, Any]:
    """checkpoint 파일에서 ``state_dict`` 를 읽어 반환한다.

    ``{"state_dict": ...}`` 형태와 state_dict 자체를 저장한 형태를 모두 지원합니다.
    payload 가 ``dict[str, Tensor]`` 가 아니면 :class:`CheckpointError` 를 던집니다.
    metadata 도 함께 필요하면 :func:`load_checkpoint_payload` 를 사용하세요.

    Raises
    ------
    TypeError
        경로 타입이 잘못된 경우.
    FileNotFoundError
        파일이 없는 경우.
    CheckpointError
        payload 구조가 잘못된 경우.
    """
    state, _ = load_checkpoint_payload(path, map_location=map_location)
    return state


def load_model_state(
    module: Any,
    path: PathLike,
    *,
    strict: bool = True,
    map_location: Optional[Union[str, Any]] = None,
) -> Any:
    """``nn.Module`` 에 checkpoint 의 ``state_dict`` 를 적재한다.

    Returns
    -------
    torch.nn.modules.module._IncompatibleKeys
        ``module.load_state_dict`` 의 원래 반환값.
    """
    if not hasattr(module, "load_state_dict"):
        raise TypeError(f"module 은 nn.Module 이어야 합니다. (got {describe(module)})")
    strict = ensure_bool("strict", strict)
    state = load_state_dict(path, map_location=map_location)
    return module.load_state_dict(state, strict=strict)
