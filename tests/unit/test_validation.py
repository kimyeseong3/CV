"""``clip_pytorch.common`` 검증 헬퍼의 경계값/예외 경로 단위 테스트.

torch 없이 실행할 수 있도록 실제 패키지 대신 테스트 전용 임시 패키지에
공통 모듈을 로드합니다 (``tests/_support.py`` 참고).
"""

from __future__ import annotations

import sys
import unittest
from fractions import Fraction
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent.parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from _support import load_common  # noqa: E402

errors = load_common("errors")
validation = load_common("validation")


class ErrorHierarchyAndDescribeTests(unittest.TestCase):
    def test_custom_errors_are_distinct_value_errors(self) -> None:
        error_types = (
            errors.ConfigError,
            errors.InputError,
            errors.CheckpointError,
        )
        for error_type in error_types:
            with self.subTest(error_type=error_type.__name__):
                self.assertTrue(issubclass(error_type, ValueError))
        self.assertFalse(issubclass(errors.ConfigError, errors.InputError))
        self.assertFalse(issubclass(errors.InputError, errors.CheckpointError))
        self.assertFalse(issubclass(errors.CheckpointError, errors.ConfigError))

    def test_describe_includes_type_and_repr(self) -> None:
        self.assertEqual(errors.describe(3), "int: 3")
        self.assertEqual(errors.describe("abc"), "str: 'abc'")
        self.assertEqual(errors.describe(None), "NoneType: None")

    def test_describe_truncates_long_values_to_limit(self) -> None:
        text = errors.describe("x" * 500)
        self.assertLessEqual(len(text), 80)
        self.assertTrue(text.endswith("..."))

        custom = errors.describe(list(range(1000)), limit=24)
        self.assertEqual(len(custom), 24)
        self.assertTrue(custom.endswith("..."))
        self.assertTrue(custom.startswith("list:"))


class EnsurePositiveIntEdgeTests(unittest.TestCase):
    def test_accepts_boundaries_and_large_values(self) -> None:
        self.assertEqual(validation.ensure_positive_int("n", 1), 1)
        self.assertEqual(validation.ensure_positive_int("n", 5, minimum=5), 5)
        self.assertEqual(validation.ensure_positive_int("n", 10**12), 10**12)
        result = validation.ensure_positive_int("n", 3)
        self.assertIs(type(result), int)

    def test_rejects_zero_negative_and_below_minimum(self) -> None:
        for value, minimum in ((0, 1), (-1, 1), (-100, 1), (4, 5)):
            with self.subTest(value=value, minimum=minimum):
                with self.assertRaises(errors.ConfigError) as ctx:
                    validation.ensure_positive_int("n", value, minimum=minimum)
                message = str(ctx.exception)
                self.assertIn("n", message)
                self.assertIn(str(minimum), message)
                self.assertIn(str(value), message)

    def test_rejects_non_integers_with_diagnostic_message(self) -> None:
        cases = (1.0, 1.5, "3", None, True, False, [1], (1,))
        for value in cases:
            with self.subTest(value=value):
                with self.assertRaises(TypeError) as ctx:
                    validation.ensure_positive_int("n", value)
                message = str(ctx.exception)
                self.assertIn("n", message)
                self.assertIn("정수", message)
                self.assertIn(type(value).__name__, message)

