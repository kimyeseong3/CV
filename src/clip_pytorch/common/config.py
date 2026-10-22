"""실행 설정 기본값과 검증 로직 (torch 의존성 없음).

노트북/스크립트/CLI 가 공통으로 쓰는 기본값을 한곳에 모으고,
값이 잘못되었을 때 일관된 예외(``TypeError`` / :class:`ConfigError`)로 알립니다.

- :func:`ensure_seed`            : 난수 시드 검증 (``0 <= seed <= MAX_SEED``)
- :func:`normalize_device_spec`  : device 문자열 정규화 (torch 없이 검증 가능)
- :class:`RunConfig`             : 실행 설정 묶음 (검증 + 직렬화 + 부분 갱신)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields, replace as _dataclass_replace
from pathlib import Path
from typing import Any, Mapping, Optional

from .errors import ConfigError, describe
from .validation import ensure_bool, ensure_positive_int, ensure_real_number

__all__ = [
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_CHECKPOINT_FILENAME",
    "DEFAULT_DEVICE_SPEC",
    "DEFAULT_EPOCHS",
    "DEFAULT_LEARNING_RATE",
    "DEFAULT_LOG_INTERVAL",
    "DEFAULT_NUM_WORKERS",
    "DEFAULT_OUTPUT_DIR",
    "DEFAULT_SEED",
    "MAX_SEED",
    "RunConfig",
    "ensure_seed",
    "normalize_device_spec",
]

#: 기본 난수 시드
DEFAULT_SEED = 0
#: ``random.seed`` / ``numpy.random.seed`` 가 받는 최대 시드 값
MAX_SEED = 2**32 - 1
#: ``None``/``"auto"`` 와 같은 의미의 기본 device 지정값
DEFAULT_DEVICE_SPEC = "auto"
#: device 지정값으로 허용하는 단순 문자열
DEVICE_TYPES = ("auto", "cpu", "cuda", "mps")
#: 인덱스를 허용하는 device 타입 (``"cuda:0"`` 형태)
INDEXED_DEVICE_TYPES = ("cuda", "mps")

DEFAULT_OUTPUT_DIR = "outputs"
DEFAULT_CHECKPOINT_FILENAME = "model.pt"
DEFAULT_EPOCHS = 1
DEFAULT_BATCH_SIZE = 4
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_LOG_INTERVAL = 10
DEFAULT_NUM_WORKERS = 0


def ensure_seed(value: Any = DEFAULT_SEED, *, name: str = "seed", maximum: int = MAX_SEED) -> int:
    """``value`` 가 ``0 <= value <= maximum`` 인 정수인지 확인하고 ``int`` 로 반환한다.

    Raises
    ------
    TypeError
        정수가 아닌 값(``bool`` 포함)이 들어온 경우.
    ValueError
        음수이거나 ``maximum`` 을 넘는 경우 (:class:`ConfigError`).
    """
    maximum = ensure_positive_int("maximum", maximum, minimum=0)
    seed = ensure_positive_int(name, value, minimum=0)
    if seed > maximum:
        raise ConfigError(f"{name} 는 {maximum} 이하여야 합니다. (got {seed})")
    return seed


def normalize_device_spec(spec: Any = None, *, name: str = "device") -> str:
    """device 지정값을 소문자 문자열로 정규화한다.

    ``None`` 은 ``"auto"`` 로 바뀌고, ``"CUDA:0"`` 같은 값은 ``"cuda:0"`` 으로 정리됩니다.
    실제 device 사용 가능 여부는 :func:`clip_pytorch.common.tensor_checks.resolve_device`
    가 확인합니다 (이 함수는 torch 없이 동작합니다).

    Parameters
    ----------
    spec:
        ``None``, ``"auto"``, ``"cpu"``, ``"cuda"``, ``"cuda:0"``, ``"mps"`` 등.
    name:
        오류 메시지에 사용할 인자 이름.

    Raises
    ------
    TypeError
        ``None`` 도 ``str`` 도 아닌 경우.
    ValueError
        빈 문자열이거나 해석할 수 없는 형식인 경우 (:class:`ConfigError`).
    """
    if spec is None:
        return DEFAULT_DEVICE_SPEC
    if not isinstance(spec, str):
        raise TypeError(f"{name} 는 None 또는 str 이어야 합니다. (got {describe(spec)})")

    text = spec.strip().lower()
    if not text:
        raise ConfigError(f"{name} 는 빈 문자열일 수 없습니다.")
    if text in DEVICE_TYPES:
        return text

    device_type, separator, index_text = text.partition(":")
    if separator and device_type in INDEXED_DEVICE_TYPES and index_text.isdigit():
        return f"{device_type}:{int(index_text)}"

    allowed = ", ".join(
        [*DEVICE_TYPES, *(f"{dtype}:<index>" for dtype in INDEXED_DEVICE_TYPES)]
    )
    raise ConfigError(f"{name} 는 {allowed} 중 하나여야 합니다. (got {spec!r})")


def _ensure_path(value: Any, *, name: str) -> Path:
    """경로 값을 ``Path`` 로 정규화한다 (빈 문자열은 거부)."""
    if not isinstance(value, (str, os.PathLike)):
        raise TypeError(f"{name} 는 str 또는 os.PathLike 여야 합니다. (got {describe(value)})")
    raw = os.fspath(value)
    if not isinstance(raw, str):
        raise ConfigError(f"{name} 경로는 str 만 지원합니다. (got {describe(raw)})")
    if not raw.strip():
        raise ConfigError(f"{name} 경로가 비어 있습니다. (got {value!r})")
    if "\x00" in raw:
        raise ConfigError(f"{name} 경로에는 NUL 문자(\\x00)가 포함될 수 없습니다.")
    return Path(raw).expanduser()


def _ensure_optional_path(value: Any, *, name: str) -> Optional[Path]:
    if value is None:
        return None
    return _ensure_path(value, name=name)


@dataclass(frozen=True)
class RunConfig:
    """노트북/CLI 실행에 공통으로 쓰는 설정 묶음.

    생성 시점에 모든 필드를 검증하므로, 잘못된 설정은 모델을 만들기 전에
    ``TypeError`` / :class:`ConfigError` 로 즉시 드러납니다.

    Example
    -------
    >>> config = RunConfig(seed=7, device="cuda:0", epochs=2, batch_size=8)
    >>> config.to_dict()["device"]
    'cuda:0'
    >>> config.replace(epochs=3).epochs
    3
    """

    seed: int = DEFAULT_SEED
    device: str = DEFAULT_DEVICE_SPEC
    deterministic: bool = False
    output_dir: Path = field(default_factory=lambda: Path(DEFAULT_OUTPUT_DIR))
    checkpoint: Optional[Path] = None
    epochs: int = DEFAULT_EPOCHS
    batch_size: int = DEFAULT_BATCH_SIZE
    learning_rate: float = DEFAULT_LEARNING_RATE
    log_interval: int = DEFAULT_LOG_INTERVAL
    num_workers: int = DEFAULT_NUM_WORKERS

    def __post_init__(self) -> None:
        object.__setattr__(self, "seed", ensure_seed(self.seed))
        object.__setattr__(self, "device", normalize_device_spec(self.device))
        object.__setattr__(self, "deterministic", ensure_bool("deterministic", self.deterministic))
        object.__setattr__(self, "output_dir", _ensure_path(self.output_dir, name="output_dir"))
        object.__setattr__(self, "checkpoint", _ensure_optional_path(self.checkpoint, name="checkpoint"))
        object.__setattr__(self, "epochs", ensure_positive_int("epochs", self.epochs))
        object.__setattr__(self, "batch_size", ensure_positive_int("batch_size", self.batch_size))
        object.__setattr__(self, "log_interval", ensure_positive_int("log_interval", self.log_interval))
        object.__setattr__(
            self, "num_workers", ensure_positive_int("num_workers", self.num_workers, minimum=0)
        )

        learning_rate = ensure_real_number(
            "learning_rate", self.learning_rate, minimum=0.0
        )
        if learning_rate <= 0.0:
            raise ConfigError(f"learning_rate 는 0 보다 커야 합니다. (got {learning_rate})")
        object.__setattr__(self, "learning_rate", learning_rate)

    def to_dict(self) -> dict[str, Any]:
        """JSON/checkpoint metadata 에 담기 좋은 순수 파이썬 ``dict`` 로 변환한다."""
        return {
            "seed": self.seed,
            "device": self.device,
            "deterministic": self.deterministic,
            "output_dir": str(self.output_dir),
            "checkpoint": None if self.checkpoint is None else str(self.checkpoint),
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "log_interval": self.log_interval,
            "num_workers": self.num_workers,
        }

    def replace(self, **changes: Any) -> "RunConfig":
        """일부 필드만 바꾼 새 설정을 반환한다 (원본은 그대로).

        Raises
        ------
        ConfigError
            알 수 없는 필드 이름이 포함된 경우.
        """
        known = {item.name for item in fields(self)}
        unknown = sorted(set(changes) - known)
        if unknown:
            raise ConfigError(f"알 수 없는 설정 필드입니다: {unknown}")
        return _dataclass_replace(self, **changes)

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "RunConfig":
        """매핑(예: CLI 인자 dict, JSON 설정)에서 :class:`RunConfig` 를 만든다.

        Raises
        ------
        TypeError
            ``mapping`` 이 매핑이 아닌 경우.
        ConfigError
            알 수 없는 키가 있는 경우.
        """
        if not isinstance(mapping, Mapping):
            raise TypeError(f"mapping 은 dict 여야 합니다. (got {describe(mapping)})")
        known = {item.name for item in fields(cls)}
        unknown = sorted(set(mapping) - known, key=repr)
        if unknown:
            raise ConfigError(f"알 수 없는 설정 필드입니다: {unknown}")
        return cls(**dict(mapping))

    def resolve_checkpoint_path(self) -> Path:
        """저장/불러오기에 쓸 기본 checkpoint 경로를 반환한다."""
        if self.checkpoint is not None:
            return self.checkpoint
        return self.output_dir / DEFAULT_CHECKPOINT_FILENAME
