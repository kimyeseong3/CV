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

    def test_bool_is_not_treated_as_int(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            validation.ensure_positive_int("n", True)
        self.assertIn("got bool: True", str(ctx.exception))


class EnsurePositiveEvenEdgeTests(unittest.TestCase):
    def test_accepts_positive_even_values(self) -> None:
        self.assertEqual(validation.ensure_positive_even("width", 2), 2)
        self.assertEqual(validation.ensure_positive_even("width", 4), 4)
        self.assertEqual(validation.ensure_positive_even("width", 100), 100)

    def test_rejects_odd_values_with_message(self) -> None:
        with self.assertRaises(errors.ConfigError) as ctx:
            validation.ensure_positive_even("width", 3)
        message = str(ctx.exception)
        self.assertIn("width", message)
        self.assertIn("짝수", message)
        self.assertIn("3", message)

    def test_rejects_values_below_minimum(self) -> None:
        for value, minimum in ((0, 2), (1, 2), (2, 3), (-2, 2)):
            with self.subTest(value=value, minimum=minimum):
                with self.assertRaises(errors.ConfigError):
                    validation.ensure_positive_even("width", value, minimum=minimum)

    def test_rejects_non_integer_types(self) -> None:
        for value in (2.0, "4", None, True, [2]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    validation.ensure_positive_even("width", value)


class EnsureBoolEdgeTests(unittest.TestCase):
    def test_accepts_only_bool(self) -> None:
        self.assertIs(validation.ensure_bool("flag", True), True)
        self.assertIs(validation.ensure_bool("flag", False), False)

    def test_rejects_truthy_lookalikes(self) -> None:
        for value in (1, 0, "true", "False", None, [True], {"flag": True}):
            with self.subTest(value=value):
                with self.assertRaises(TypeError) as ctx:
                    validation.ensure_bool("flag", value)
                message = str(ctx.exception)
                self.assertIn("flag", message)
                self.assertIn("bool", message)
                self.assertIn(type(value).__name__, message)


class EnsureRealNumberEdgeTests(unittest.TestCase):
    def test_accepts_int_and_real_numbers_as_float(self) -> None:
        self.assertEqual(validation.ensure_real_number("eps", 1), 1.0)
        self.assertIsInstance(validation.ensure_real_number("eps", 1), float)
        fraction = validation.ensure_real_number("ratio", Fraction(1, 2))
        self.assertEqual(fraction, 0.5)
        self.assertIsInstance(fraction, float)

    def test_bounds_are_inclusive(self) -> None:
        self.assertEqual(validation.ensure_real_number("p", 0, minimum=0), 0.0)
        self.assertEqual(validation.ensure_real_number("p", 5, minimum=0, maximum=5), 5.0)
        self.assertEqual(validation.ensure_real_number("p", 0.5, minimum=0.5, maximum=0.5), 0.5)

    def test_rejects_values_outside_bounds_with_context(self) -> None:
        with self.assertRaises(errors.ConfigError) as low:
            validation.ensure_real_number("eps", -0.1, minimum=0.0)
        self.assertIn("eps", str(low.exception))
        self.assertIn("0.0", str(low.exception))
        self.assertIn("-0.1", str(low.exception))

        with self.assertRaises(errors.ConfigError) as high:
            validation.ensure_real_number("p", 1.0001, maximum=1.0)
        self.assertIn("p", str(high.exception))
        self.assertIn("1.0", str(high.exception))
        self.assertIn("1.0001", str(high.exception))

    def test_rejects_non_finite_values(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(errors.ConfigError) as ctx:
                    validation.ensure_real_number("eps", value)
                self.assertIn("eps", str(ctx.exception))
                self.assertIn("유한", str(ctx.exception))

    def test_rejects_non_real_types(self) -> None:
        for value in (True, False, "1.0", None, [1.0], 1 + 2j):
            with self.subTest(value=value):
                with self.assertRaises(TypeError) as ctx:
                    validation.ensure_real_number("eps", value)
                message = str(ctx.exception)
                self.assertIn("eps", message)
                self.assertIn("실수", message)
                self.assertIn(type(value).__name__, message)


class EnsureChoiceEdgeTests(unittest.TestCase):
    def test_accepts_any_listed_choice(self) -> None:
        self.assertEqual(validation.ensure_choice("mode", "cpu", ("cpu", "cuda")), "cpu")
        self.assertEqual(validation.ensure_choice("mode", "cuda", ["cpu", "cuda"]), "cuda")

    def test_rejects_unknown_choice_and_lists_options(self) -> None:
        with self.assertRaises(errors.ConfigError) as ctx:
            validation.ensure_choice("mode", "tpu", ("cpu", "cuda"))
        message = str(ctx.exception)
        self.assertIn("mode", message)
        self.assertIn("tpu", message)
        self.assertIn("cpu", message)
        self.assertIn("cuda", message)

    def test_empty_choices_rejects_everything(self) -> None:
        with self.assertRaises(errors.ConfigError):
            validation.ensure_choice("mode", "cpu", ())

    def test_rejects_non_string_values(self) -> None:
        for value in (None, 1, ["cpu"], True):
            with self.subTest(value=value):
                with self.assertRaises(TypeError) as ctx:
                    validation.ensure_choice("mode", value, ("cpu", "cuda"))
                self.assertIn("mode", str(ctx.exception))
                self.assertIn("문자열", str(ctx.exception))


class EnsureDivisibleEdgeTests(unittest.TestCase):
    def test_accepts_divisible_values_including_zero(self) -> None:
        validation.ensure_divisible("a", 16, "b", 4)
        validation.ensure_divisible("a", 0, "b", 3)
        validation.ensure_divisible("a", 0, "b", 1)
        validation.ensure_divisible("a", 12, "b", 1)

    def test_rejects_non_divisible_value_with_both_names(self) -> None:
        with self.assertRaises(errors.ConfigError) as ctx:
            validation.ensure_divisible("a", 16, "b", 5)
        message = str(ctx.exception)
        self.assertIn("a(16)", message)
        self.assertIn("b(5)", message)
        self.assertIn("나누어", message)

    def test_rejects_zero_and_negative_divisor(self) -> None:
        for divisor in (0, -1, -4):
            with self.subTest(divisor=divisor):
                with self.assertRaises(errors.ConfigError) as ctx:
                    validation.ensure_divisible("a", 16, "b", divisor)
                message = str(ctx.exception)
                self.assertIn("b", message)
                self.assertIn(str(divisor), message)
                self.assertIn("1 이상", message)

    def test_rejects_negative_value(self) -> None:
        with self.assertRaises(errors.ConfigError) as ctx:
            validation.ensure_divisible("a", -4, "b", 4)
        message = str(ctx.exception)
        self.assertIn("a", message)
        self.assertIn("-4", message)
        self.assertIn("0 이상", message)

    def test_rejects_non_integer_value_or_divisor(self) -> None:
        for value in (16.0, "16", None, True):
            with self.subTest(value=value):
                with self.assertRaises(TypeError) as ctx:
                    validation.ensure_divisible("a", value, "b", 4)
                self.assertIn("a", str(ctx.exception))
        for divisor in (4.0, "4", None, False):
            with self.subTest(divisor=divisor):
                with self.assertRaises(TypeError) as ctx:
                    validation.ensure_divisible("a", 16, "b", divisor)
                self.assertIn("b", str(ctx.exception))


class EnsureStageSizesEdgeTests(unittest.TestCase):
    def test_accepts_any_iterable_of_sizes(self) -> None:
        self.assertEqual(validation.ensure_stage_sizes([1, 2, 3, 4]), (1, 2, 3, 4))
        self.assertEqual(validation.ensure_stage_sizes((1, 1, 1, 1)), (1, 1, 1, 1))
        self.assertEqual(validation.ensure_stage_sizes(range(1, 5)), (1, 2, 3, 4))
        generator = (size for size in (2, 2, 2, 2))
        self.assertEqual(validation.ensure_stage_sizes(generator), (2, 2, 2, 2))

    def test_rejects_empty_and_wrong_stage_counts(self) -> None:
        for layers in ([], [1], [1, 2, 3], [1, 2, 3, 4, 5]):
            with self.subTest(layers=layers):
                with self.assertRaises(errors.ConfigError) as ctx:
                    validation.ensure_stage_sizes(layers)
                message = str(ctx.exception)
                self.assertIn("layers", message)
                self.assertIn("4개", message)
                self.assertIn(repr(layers), message)

    def test_rejects_non_positive_or_negative_sizes_with_index(self) -> None:
        with self.assertRaises(errors.ConfigError) as zero_ctx:
            validation.ensure_stage_sizes([1, 0, 1, 1])
        self.assertIn("layers[1]", str(zero_ctx.exception))

        with self.assertRaises(errors.ConfigError) as neg_ctx:
            validation.ensure_stage_sizes([1, 2, -1, 1])
        message = str(neg_ctx.exception)
        self.assertIn("layers[2]", message)
        self.assertIn("-1", message)

    def test_rejects_non_integer_elements_and_bool(self) -> None:
        for element in ("x", 1.5, None, True, [1]):
            with self.subTest(element=element):
                with self.assertRaises(TypeError) as ctx:
                    validation.ensure_stage_sizes([1, element, 1, 1])
                message = str(ctx.exception)
                self.assertIn("layers", message)
                self.assertIn("layers[1]", message)

    def test_rejects_non_iterable_or_string_sequence(self) -> None:
        for value in (5, "1234", b"1234", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError) as ctx:
                    validation.ensure_stage_sizes(value)
                self.assertIn("layers", str(ctx.exception))
                self.assertIn("시퀀스", str(ctx.exception))

    def test_custom_name_and_stage_count_are_used_in_messages(self) -> None:
        self.assertEqual(
            validation.ensure_stage_sizes([1, 2, 3], stages=3, name="blocks"),
            (1, 2, 3),
        )
        with self.assertRaises(errors.ConfigError) as ctx:
            validation.ensure_stage_sizes([1, 2], stages=3, name="blocks")
        message = str(ctx.exception)
        self.assertIn("blocks", message)
        self.assertIn("3개", message)


class EnsureNdimEdgeTests(unittest.TestCase):
    def test_accepts_matching_dimensions_including_scalar(self) -> None:
        validation.ensure_ndim("입력", (2, 3, 4, 4), 4)
        validation.ensure_ndim("입력", (4,), 1)
        validation.ensure_ndim("입력", (), 0)

    def test_rejects_mismatched_dimension_with_shape_in_message(self) -> None:
        with self.assertRaises(errors.InputError) as ctx:
            validation.ensure_ndim("입력", (2, 3, 4), 4)
        message = str(ctx.exception)
        self.assertIn("입력", message)
        self.assertIn("4차원", message)
        self.assertIn("(2, 3, 4)", message)

        with self.assertRaises(errors.InputError):
            validation.ensure_ndim("입력", (1,), 0)


if __name__ == "__main__":
    unittest.main()
