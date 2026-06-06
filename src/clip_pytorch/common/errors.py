"""검증 과정에서 사용하는 예외 타입과 메시지 컨텍스트 헬퍼.

모든 커스텀 예외는 표준 예외(``ValueError``)를 상속하므로
기존 코드처럼 ``ValueError`` 만 잡아도 그대로 동작합니다.
호출자는 필요할 때 더 구체적인 타입(``ConfigError`` / ``InputError`` /
``CheckpointError``)을 잡아 원인을 구분할 수 있습니다.

- :class:`ConfigError`    : 모델/함수 **설정 파라미터** 가 허용 범위를 벗어난 경우
- :class:`InputError`     : **입력 텐서** 의 차원/크기/내용이 규약과 다른 경우
- :class:`CheckpointError`: **checkpoint payload** 구조가 기대한 형식이 아닌 경우

이 모듈은 torch 없이 import 할 수 있습니다.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "CheckpointError",
    "ConfigError",
    "InputError",
    "describe",
]


class ConfigError(ValueError):
    """설정 파라미터가 허용 범위를 벗어난 경우 (``ValueError`` 하위 타입)."""


class InputError(ValueError):
    """입력 텐서의 차원/크기/내용이 규약과 다른 경우 (``ValueError`` 하위 타입)."""


class CheckpointError(ValueError):
    """checkpoint payload 구조가 기대한 형식이 아닌 경우 (``ValueError`` 하위 타입)."""


def describe(value: Any, *, limit: int = 80) -> str:
    """오류 메시지에 넣을 ``type(value): value`` 요약 문자열을 만든다.

    너무 긴 값(예: 큰 텐서/리스트)은 ``limit`` 글자에서 잘라 메시지가
    폭발하지 않도록 합니다.
    """
    text = f"{type(value).__name__}: {value!r}"
    if len(text) > limit:
        text = text[: limit - 3] + "..."
    return text
