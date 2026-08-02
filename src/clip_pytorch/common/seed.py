"""재현 가능한 실행을 위한 난수 시드 설정.

``torch`` / ``numpy`` 는 설치되어 있을 때만 사용하므로, 표준 라이브러리만 있는
환경에서도 :func:`set_seed` 는 ``random`` 시드만 설정하고 정상 동작합니다.

Example
-------
>>> import random
>>> first = set_seed(7)
>>> values_a = [random.random() for _ in range(3)]
>>> second = set_seed(7)
>>> values_a == [random.random() for _ in range(3)]
True
"""

from __future__ import annotations

import random
from typing import Any, Optional

from .config import DEFAULT_SEED, MAX_SEED, ensure_seed
from .errors import describe
from .validation import ensure_bool, ensure_positive_int

__all__ = ["seed_worker", "set_seed"]


def _optional_torch() -> Any:
    """설치되어 있으면 ``torch`` 모듈을, 아니면 ``None`` 을 반환한다."""
    try:
        import torch
    except ImportError:  # pragma: no cover - 환경 의존
        return None
    return torch


def _optional_numpy() -> Any:
    """설치되어 있으면 ``numpy`` 모듈을, 아니면 ``None`` 을 반환한다."""
    try:
        import numpy
    except ImportError:  # pragma: no cover - 환경 의존
        return None
    return numpy


def set_seed(seed: Any = DEFAULT_SEED, *, deterministic: bool = False) -> int:
    """파이썬/numpy/torch 난수 시드를 한 번에 설정하고 검증된 시드를 반환한다.

    Parameters
    ----------
    seed:
        ``0 <= seed <= 2**32 - 1`` 인 정수. 다른 값은 검증 단계에서 예외를 던진다.
    deterministic:
        ``True`` 이면 torch 의 결정론적 알고리즘과 cuDNN 설정까지 켠다
        (재현성은 올라가지만 일부 연산은 느려지거나 지원되지 않을 수 있음).

    Raises
    ------
    TypeError
        ``seed`` 가 정수(``bool`` 제외)가 아니거나 ``deterministic`` 이 bool 이 아닌 경우.
    ValueError
        ``seed`` 가 범위를 벗어난 경우 (:class:`ConfigError`).
    """
    value = ensure_seed(seed)
    deterministic = ensure_bool("deterministic", deterministic)

    random.seed(value)

    numpy = _optional_numpy()
    if numpy is not None:
        numpy.random.seed(value % (MAX_SEED + 1))

    torch = _optional_torch()
    if torch is not None:
        torch.manual_seed(value)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(value)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            use_deterministic = getattr(torch, "use_deterministic_algorithms", None)
            if callable(use_deterministic):
                try:
                    use_deterministic(True, warn_only=True)
                except (RuntimeError, TypeError):  # pragma: no cover - torch 버전 의존
                    pass
    return value


def seed_worker(worker_id: Any = 0) -> None:
    """``DataLoader(worker_init_fn=seed_worker)`` 용 워커별 시드 설정 함수.

    ``torch`` 가 있으면 ``torch.initial_seed()`` 를 기준으로 워커마다 다른 시드를
    만들고, 없으면 현재 ``random`` 상태를 기준으로 같은 목적을 수행합니다.

    Raises
    ------
    TypeError
        ``worker_id`` 가 정수가 아닌 경우.
    ValueError
        ``worker_id`` 가 음수인 경우 (:class:`ConfigError`).
    """
    worker = ensure_positive_int("worker_id", worker_id, minimum=0)
    torch = _optional_torch()
    if torch is not None:
        worker_seed = int(torch.initial_seed()) % (MAX_SEED + 1) + worker
    else:
        worker_seed = (random.getrandbits(32) + worker) % (MAX_SEED + 1)
    worker_seed %= MAX_SEED + 1

    random.seed(worker_seed)
    numpy = _optional_numpy()
    if numpy is not None:
        numpy.random.seed(worker_seed)


def describe_seed(seed: Any) -> str:  # pragma: no cover - 진단용
    """로그에 남길 시드 요약 문자열을 반환한다."""
    try:
        return f"seed={ensure_seed(seed)}"
    except (TypeError, ValueError):
        return f"seed=<invalid: {describe(seed)}>"
