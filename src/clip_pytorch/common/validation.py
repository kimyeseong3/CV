"""공통 인자 검증 헬퍼 (torch 의존성 없음).

모델 생성자와 ``forward`` 에서 반복되는 경계값 검증을 한곳에 모았습니다.
torch 없이도 import 할 수 있도록 순수 파이썬으로만 작성합니다.

예외 규약
---------
- 타입이 잘못된 경우 ``TypeError``
- 값의 범위가 잘못된 경우 :class:`~clip_pytorch.common.errors.ConfigError`
  (``ValueError`` 하위 타입)
- 입력 텐서의 차원이 잘못된 경우 :class:`~clip_pytorch.common.errors.InputError`
  (``ValueError`` 하위 타입)
"""

from __future__ import annotations

import math
from numbers import Integral, Real
from typing import Any, Iterable, Sequence, Tuple

from .errors import ConfigError, InputError, describe

__all__ = [
    "ensure_bool",
    "ensure_choice",
    "ensure_divisible",
    "ensure_ndim",
    "ensure_positive_even",
    "ensure_positive_int",
    "ensure_real_number",
    "ensure_stage_sizes",
]


def ensure_positive_int(name: str, value: Any, *, minimum: int = 1) -> int:
    """``value`` 가 ``minimum`` 이상의 정수인지 확인하고 ``int`` 로 반환한다.

    Raises
    ------
    TypeError
        정수가 아닌 값(``bool`` 포함)이 들어온 경우.
    ValueError
        ``minimum`` 보다 작은 경우.
    """
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} 는 정수여야 합니다. (got {describe(value)})")
    result = int(value)
    if result < minimum:
        raise ConfigError(f"{name} 는 {minimum} 이상이어야 합니다. (got {result})")
    return result


def ensure_positive_even(name: str, value: Any, *, minimum: int = 2) -> int:
    """``value`` 가 ``minimum`` 이상의 짝수인지 확인하고 ``int`` 로 반환한다."""
    result = ensure_positive_int(name, value, minimum=minimum)
    if result % 2 != 0:
        raise ConfigError(f"{name} 는 짝수여야 합니다. (got {result})")
    return result


def ensure_bool(name: str, value: Any) -> bool:
    """``value`` 가 ``bool`` 인지 확인하고 그대로 반환한다.

    ``0``/``1`` 같은 정수를 조용히 ``True``/``False`` 로 바꾸지 않도록
    ``bool`` 타입만 허용합니다.
    """
    if not isinstance(value, bool):
        raise TypeError(f"{name} 는 bool 이어야 합니다. (got {describe(value)})")
    return value


def ensure_real_number(
    name: str,
    value: Any,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    """``value`` 가 유한한 실수이고 ``[minimum, maximum]`` 범위인지 확인한다.

    ``minimum``/``maximum`` 은 경계값을 **포함**합니다.

    Raises
    ------
    TypeError
        ``bool`` 또는 실수가 아닌 값이 들어온 경우.
    ValueError
        ``NaN``/``inf`` 이거나 범위를 벗어난 경우.
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} 는 실수여야 합니다. (got {describe(value)})")
    result = float(value)
    if not math.isfinite(result):
        raise ConfigError(f"{name} 는 유한한 실수여야 합니다. (got {result})")
    if minimum is not None and result < minimum:
        raise ConfigError(f"{name} 는 {minimum} 이상이어야 합니다. (got {result})")
    if maximum is not None and result > maximum:
        raise ConfigError(f"{name} 는 {maximum} 이하여야 합니다. (got {result})")
    return result


def ensure_choice(name: str, value: Any, choices: Sequence[str]) -> str:
    """``value`` 가 ``choices`` 중 하나인지 확인하고 반환한다.

    Raises
    ------
    TypeError
        문자열이 아닌 값이 들어온 경우.
    ValueError
        허용된 선택지가 아닌 경우.
    """
    options = tuple(choices)
    if not isinstance(value, str):
        raise TypeError(f"{name} 는 문자열이어야 합니다. (got {describe(value)})")
    if value not in options:
        raise ConfigError(f"{name} 는 {options} 중 하나여야 합니다. (got {value!r})")
    return value


def ensure_divisible(name: str, value: int, divisor_name: str, divisor: int) -> None:
    """``value`` 가 ``divisor`` 로 나누어 떨어지는지 확인한다.

    ``value`` 는 0 이상, ``divisor`` 는 1 이상의 정수여야 한다.

    Raises
    ------
    TypeError
        ``value``/``divisor`` 가 정수(``bool`` 제외)가 아닌 경우.
    ValueError
        범위가 잘못되었거나 나누어 떨어지지 않는 경우 (:class:`ConfigError`).
    """
    checked_value = ensure_positive_int(name, value, minimum=0)
    checked_divisor = ensure_positive_int(divisor_name, divisor, minimum=1)
    if checked_value % checked_divisor != 0:
        raise ConfigError(
            f"{name}({checked_value}) 은 {divisor_name}({checked_divisor}) 로 나누어 떨어져야 합니다."
        )


def ensure_stage_sizes(
    layers: Iterable[Any],
    *,
    stages: int = 4,
    name: str = "layers",
) -> Tuple[int, ...]:
    """ResNet 4-stage 구성 ``layers`` 를 검증하고 ``tuple[int, ...]`` 로 반환한다.

    Raises
    ------
    TypeError
        ``layers`` 가 정수 시퀀스가 아닌 경우.
    ValueError
        stage 개수가 ``stages`` 와 다르거나, 각 값이 1 미만인 경우.
    """
    if isinstance(layers, (str, bytes)):
        raise TypeError(f"{name} 는 정수 시퀀스여야 합니다. (got {describe(layers)})")
    try:
        sizes = tuple(
            ensure_positive_int(f"{name}[{index}]", size)
            for index, size in enumerate(layers)
        )
    except TypeError as exc:
        raise TypeError(
            f"{name} 는 정수 시퀀스여야 합니다. (got {describe(layers)}; {exc})"
        ) from exc

    if len(sizes) != stages:
        raise ConfigError(
            f"{name} 는 {stages}개 stage 크기를 가져야 합니다. (got {list(sizes)!r})"
        )
    return sizes


def ensure_ndim(name: str, shape: Sequence[int], ndim: int) -> None:
    """텐서 ``shape`` 의 차원 수가 ``ndim`` 인지 확인한다.

    Raises
    ------
    ValueError
        차원 수가 ``ndim`` 과 다른 경우 (:class:`InputError`).
    """
    if len(shape) != ndim:
        raise InputError(
            f"{name} 는 {ndim}차원이어야 합니다. (got shape={tuple(int(d) for d in shape)})"
        )
