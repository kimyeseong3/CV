"""``clip_pytorch.common`` 의 torch 불필요 모듈 단위 테스트.

패키지 ``__init__`` 이 torch 를 import 하므로, ``clip_pytorch`` /
``clip_pytorch.common`` 을 빈 패키지 스텁으로 등록한 뒤 파일 경로로 직접
모듈을 로드합니다. 덕분에 torch 가 설치되지 않은 환경에서도
``errors`` / ``validation`` / ``checkpoint`` / ``tensor_checks`` 의
torch 비의존 로직을 그대로 검증할 수 있습니다.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parent.parent
PACKAGE_DIR = ROOT / "src" / "clip_pytorch"
COMMON_DIR = PACKAGE_DIR / "common"


def _install_stub_packages() -> None:
    """torch 를 import 하지 않도록 상위 패키지를 빈 패키지로 등록한다."""
    for name, path in (("clip_pytorch", PACKAGE_DIR), ("clip_pytorch.common", COMMON_DIR)):
        if name in sys.modules:
            continue
        package = ModuleType(name)
        package.__path__ = [str(path)]
        package.__package__ = name
        sys.modules[name] = package


def _load(module_name: str) -> ModuleType:
    """``clip_pytorch.common.<module_name>`` 을 파일 경로로 로드한다."""
    _install_stub_packages()
    full_name = f"clip_pytorch.common.{module_name}"
    existing = sys.modules.get(full_name)
    if existing is not None and getattr(existing, "__file__", None):
        return existing
    path = COMMON_DIR / f"{module_name}.py"
    spec = importlib.util.spec_from_file_location(full_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = module
    spec.loader.exec_module(module)
    return module


errors = _load("errors")
validation = _load("validation")
checkpoint = _load("checkpoint")
tensor_checks = _load("tensor_checks")


class EnsurePositiveIntTests(unittest.TestCase):
    def test_accepts_valid_values(self) -> None:
        self.assertEqual(validation.ensure_positive_int("n", 3), 3)
        self.assertEqual(validation.ensure_positive_int("n", 5, minimum=5), 5)
        self.assertIsInstance(validation.ensure_positive_int("n", 3), int)

    def test_rejects_too_small(self) -> None:
        with self.assertRaises(ValueError):
            validation.ensure_positive_int("n", 0)
        with self.assertRaises(ValueError):
            validation.ensure_positive_int("n", -2)
        with self.assertRaises(ValueError):
            validation.ensure_positive_int("n", 3, minimum=4)

    def test_rejects_non_integers(self) -> None:
        for value in (1.5, "3", None, True, False, [1]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    validation.ensure_positive_int("n", value)

    def test_raises_config_error(self) -> None:
        with self.assertRaises(errors.ConfigError):
            validation.ensure_positive_int("n", 0)


class EnsurePositiveEvenTests(unittest.TestCase):
    def test_accepts_even(self) -> None:
        self.assertEqual(validation.ensure_positive_even("width", 4), 4)
        self.assertEqual(validation.ensure_positive_even("width", 2), 2)

    def test_rejects_odd(self) -> None:
        with self.assertRaises(ValueError):
            validation.ensure_positive_even("width", 3)

    def test_rejects_too_small(self) -> None:
        with self.assertRaises(ValueError):
            validation.ensure_positive_even("width", 0)
        with self.assertRaises(ValueError):
            validation.ensure_positive_even("width", 1)

    def test_rejects_non_integer(self) -> None:
        with self.assertRaises(TypeError):
            validation.ensure_positive_even("width", "4")


class EnsureDivisibleTests(unittest.TestCase):
    def test_accepts_divisible(self) -> None:
        validation.ensure_divisible("a", 16, "b", 4)
        validation.ensure_divisible("a", 0, "b", 3)

    def test_rejects_not_divisible(self) -> None:
        with self.assertRaises(ValueError):
            validation.ensure_divisible("a", 16, "b", 5)

    def test_rejects_zero_divisor(self) -> None:
        with self.assertRaises(ValueError):
            validation.ensure_divisible("a", 16, "b", 0)


class EnsureStageSizesTests(unittest.TestCase):
    def test_returns_tuple_of_ints(self) -> None:
        self.assertEqual(validation.ensure_stage_sizes([3, 4, 6, 3]), (3, 4, 6, 3))
        self.assertEqual(validation.ensure_stage_sizes((1, 1, 1, 1)), (1, 1, 1, 1))

    def test_rejects_wrong_stage_count(self) -> None:
        with self.assertRaises(ValueError):
            validation.ensure_stage_sizes([1, 2, 3])
        with self.assertRaises(ValueError):
            validation.ensure_stage_sizes([1, 2, 3, 4, 5])

    def test_rejects_non_positive_stage_sizes(self) -> None:
        with self.assertRaises(ValueError):
            validation.ensure_stage_sizes([1, 0, 1, 1])
        with self.assertRaises(ValueError):
            validation.ensure_stage_sizes([1, 2, -1, 1])

    def test_rejects_non_integer_sequence(self) -> None:
        with self.assertRaises(TypeError):
            validation.ensure_stage_sizes([1, "x", 1, 1])
        with self.assertRaises(TypeError):
            validation.ensure_stage_sizes(5)


class EnsureNdimTests(unittest.TestCase):
    def test_accepts_matching_dimension(self) -> None:
        validation.ensure_ndim("입력", (2, 3, 4, 4), 4)
        validation.ensure_ndim("입력", (4,), 1)

    def test_rejects_mismatched_dimension(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            validation.ensure_ndim("입력", (2, 3, 4), 4)
        self.assertIn("(2, 3, 4)", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
