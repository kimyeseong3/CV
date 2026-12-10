"""``clip_pytorch.common`` 의 torch 불필요 모듈 단위 테스트.

패키지 ``__init__`` 이 torch 를 import 하므로, ``clip_pytorch`` /
``clip_pytorch.common`` 을 빈 패키지 스텁으로 등록한 뒤 파일 경로로 직접
모듈을 로드합니다. 덕분에 torch 가 설치되지 않은 환경에서도
``errors`` / ``validation`` / ``checkpoint`` / ``tensor_checks`` 의
torch 비의존 로직을 그대로 검증할 수 있습니다.
"""

from __future__ import annotations

import importlib.util
import json
import random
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
config = _load("config")
seed = _load("seed")
checkpoint = _load("checkpoint")
io = _load("io")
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


class EnsureBoolTests(unittest.TestCase):
    def test_accepts_bool(self) -> None:
        self.assertIs(validation.ensure_bool("flag", True), True)
        self.assertIs(validation.ensure_bool("flag", False), False)

    def test_rejects_non_bool(self) -> None:
        for value in (1, 0, "true", None, [True]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    validation.ensure_bool("flag", value)


class EnsureRealNumberTests(unittest.TestCase):
    def test_accepts_numbers_in_range(self) -> None:
        self.assertEqual(validation.ensure_real_number("eps", 1, minimum=0), 1.0)
        self.assertIsInstance(validation.ensure_real_number("eps", 1), float)
        self.assertEqual(validation.ensure_real_number("p", 5, minimum=0, maximum=5), 5.0)

    def test_rejects_out_of_range(self) -> None:
        with self.assertRaises(errors.ConfigError):
            validation.ensure_real_number("eps", -1, minimum=0)
        with self.assertRaises(errors.ConfigError):
            validation.ensure_real_number("p", 1.5, maximum=1)

    def test_rejects_non_finite(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(errors.ConfigError):
                    validation.ensure_real_number("eps", value)

    def test_rejects_non_numbers(self) -> None:
        for value in (True, "1.0", None, [1.0]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    validation.ensure_real_number("eps", value)


class EnsureChoiceTests(unittest.TestCase):
    def test_accepts_choice(self) -> None:
        self.assertEqual(validation.ensure_choice("mode", "cpu", ("cpu", "cuda")), "cpu")

    def test_rejects_unknown_choice(self) -> None:
        with self.assertRaises(errors.ConfigError) as ctx:
            validation.ensure_choice("mode", "tpu", ("cpu", "cuda"))
        self.assertIn("tpu", str(ctx.exception))

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            validation.ensure_choice("mode", 1, ("cpu", "cuda"))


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
        with self.assertRaises(TypeError):
            validation.ensure_stage_sizes("1234")

    def test_error_message_contains_index(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            validation.ensure_stage_sizes([1, "x", 1, 1])
        self.assertIn("layers[1]", str(ctx.exception))


class EnsureNdimTests(unittest.TestCase):
    def test_accepts_matching_dimension(self) -> None:
        validation.ensure_ndim("입력", (2, 3, 4, 4), 4)
        validation.ensure_ndim("입력", (4,), 1)

    def test_rejects_mismatched_dimension(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            validation.ensure_ndim("입력", (2, 3, 4), 4)
        self.assertIn("(2, 3, 4)", str(ctx.exception))

    def test_raises_input_error(self) -> None:
        with self.assertRaises(errors.InputError):
            validation.ensure_ndim("입력", (2, 3), 4)


class ErrorTypeTests(unittest.TestCase):
    def test_custom_errors_are_value_errors(self) -> None:
        for error_type in (errors.ConfigError, errors.InputError, errors.CheckpointError):
            with self.subTest(error_type=error_type.__name__):
                self.assertTrue(issubclass(error_type, ValueError))

    def test_describe_includes_type_and_truncates(self) -> None:
        self.assertEqual(errors.describe(3), "int: 3")
        long_text = errors.describe("x" * 500)
        self.assertLessEqual(len(long_text), 80)
        self.assertTrue(long_text.endswith("..."))


class CheckpointPathTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmpdir = Path(self._tmp.name)
        self.file = self.tmpdir / "model.pt"
        self.file.write_bytes(b"stub")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_accepts_existing_file(self) -> None:
        result = checkpoint.ensure_checkpoint_path(self.file)
        self.assertTrue(result.is_file())
        self.assertEqual(result, self.file.resolve())
        self.assertEqual(checkpoint.ensure_checkpoint_path(str(self.file)), result)

    def test_missing_file_raises_file_not_found(self) -> None:
        missing = self.tmpdir / "missing.pt"
        with self.assertRaises(FileNotFoundError) as ctx:
            checkpoint.ensure_checkpoint_path(missing)
        self.assertIn("missing.pt", str(ctx.exception))

    def test_must_exist_false_allows_new_path(self) -> None:
        new_path = self.tmpdir / "nested" / "new.pt"
        result = checkpoint.ensure_checkpoint_path(new_path, must_exist=False)
        self.assertFalse(result.exists())

    def test_directory_raises_checkpoint_error(self) -> None:
        with self.assertRaises(errors.CheckpointError) as ctx:
            checkpoint.ensure_checkpoint_path(self.tmpdir, must_exist=False)
        self.assertIn("파일", str(ctx.exception))

    def test_empty_path_rejected(self) -> None:
        for value in ("", "   "):
            with self.subTest(value=value):
                with self.assertRaises(errors.CheckpointError):
                    checkpoint.ensure_checkpoint_path(value, must_exist=False)

    def test_non_path_type_rejected(self) -> None:
        for value in (None, 123, ["model.pt"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    checkpoint.ensure_checkpoint_path(value)  # type: ignore[arg-type]


class EnsureSeedTests(unittest.TestCase):
    def test_accepts_valid_seeds(self) -> None:
        self.assertEqual(config.ensure_seed(0), 0)
        self.assertEqual(config.ensure_seed(42), 42)
        self.assertEqual(config.ensure_seed(config.MAX_SEED), config.MAX_SEED)
        self.assertEqual(config.ensure_seed(), config.DEFAULT_SEED)

    def test_rejects_negative_and_too_large(self) -> None:
        with self.assertRaises(errors.ConfigError):
            config.ensure_seed(-1)
        with self.assertRaises(errors.ConfigError):
            config.ensure_seed(config.MAX_SEED + 1)

    def test_rejects_non_integer(self) -> None:
        for value in (1.5, "0", None, True, [0]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    config.ensure_seed(value)

    def test_custom_maximum(self) -> None:
        self.assertEqual(config.ensure_seed(3, maximum=3), 3)
        with self.assertRaises(errors.ConfigError):
            config.ensure_seed(4, maximum=3)


class NormalizeDeviceSpecTests(unittest.TestCase):
    def test_none_becomes_auto(self) -> None:
        self.assertEqual(config.normalize_device_spec(None), "auto")
        self.assertEqual(config.normalize_device_spec(), config.DEFAULT_DEVICE_SPEC)

    def test_normalizes_case_and_whitespace(self) -> None:
        self.assertEqual(config.normalize_device_spec(" CPU "), "cpu")
        self.assertEqual(config.normalize_device_spec("CUDA"), "cuda")
        self.assertEqual(config.normalize_device_spec("Cuda:00"), "cuda:0")
        self.assertEqual(config.normalize_device_spec("auto"), "auto")

    def test_rejects_unknown_specs(self) -> None:
        for value in ("", "   ", "tpu", "cuda:", "cuda:x", "gpu:0"):
            with self.subTest(value=value):
                with self.assertRaises(errors.ConfigError):
                    config.normalize_device_spec(value)

    def test_rejects_non_string(self) -> None:
        for value in (0, 1.0, ["cpu"], object()):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    config.normalize_device_spec(value)


class RunConfigTests(unittest.TestCase):
    def test_defaults(self) -> None:
        run_config = config.RunConfig()
        self.assertEqual(run_config.seed, config.DEFAULT_SEED)
        self.assertEqual(run_config.device, "auto")
        self.assertFalse(run_config.deterministic)
        self.assertEqual(run_config.epochs, 1)
        self.assertEqual(run_config.batch_size, config.DEFAULT_BATCH_SIZE)
        self.assertEqual(run_config.num_workers, 0)
        self.assertIsNone(run_config.checkpoint)
        self.assertEqual(run_config.output_dir, Path(config.DEFAULT_OUTPUT_DIR))

    def test_validates_fields(self) -> None:
        with self.assertRaises(errors.ConfigError):
            config.RunConfig(epochs=0)
        with self.assertRaises(TypeError):
            config.RunConfig(epochs=1.0)  # type: ignore[arg-type]
        with self.assertRaises(errors.ConfigError):
            config.RunConfig(device="tpu")
        with self.assertRaises(errors.ConfigError):
            config.RunConfig(learning_rate=0.0)
        with self.assertRaises(errors.ConfigError):
            config.RunConfig(learning_rate=-1.0)
        with self.assertRaises(TypeError):
            config.RunConfig(deterministic="yes")  # type: ignore[arg-type]
        with self.assertRaises(errors.ConfigError):
            config.RunConfig(output_dir="   ")
        with self.assertRaises(TypeError):
            config.RunConfig(output_dir=123)  # type: ignore[arg-type]
        with self.assertRaises(errors.ConfigError):
            config.RunConfig(num_workers=-1)
        with self.assertRaises(errors.ConfigError):
            config.RunConfig(batch_size=0)

    def test_normalizes_device_and_paths(self) -> None:
        run_config = config.RunConfig(
            device=" CUDA:0 ", output_dir="out/run", checkpoint="ckpt/model.pt"
        )
        self.assertEqual(run_config.device, "cuda:0")
        self.assertEqual(run_config.output_dir, Path("out/run"))
        self.assertEqual(run_config.checkpoint, Path("ckpt/model.pt"))

    def test_replace_returns_new_config(self) -> None:
        base = config.RunConfig(seed=1, epochs=1)
        updated = base.replace(epochs=3, batch_size=8)
        self.assertEqual((base.epochs, base.batch_size), (1, config.DEFAULT_BATCH_SIZE))
        self.assertEqual((updated.epochs, updated.batch_size), (3, 8))
        self.assertEqual(updated.seed, 1)

    def test_replace_rejects_unknown_field(self) -> None:
        with self.assertRaises(errors.ConfigError):
            config.RunConfig().replace(unknown=1)

    def test_to_dict_round_trip(self) -> None:
        run_config = config.RunConfig(
            seed=7, device="cpu", output_dir="out", checkpoint="out/m.pt", epochs=2
        )
        payload = run_config.to_dict()
        self.assertEqual(json.loads(json.dumps(payload))["seed"], 7)
        self.assertEqual(config.RunConfig.from_mapping(payload), run_config)

    def test_from_mapping_errors(self) -> None:
        with self.assertRaises(TypeError):
            config.RunConfig.from_mapping([("seed", 1)])  # type: ignore[arg-type]
        with self.assertRaises(errors.ConfigError):
            config.RunConfig.from_mapping({"seed": 1, "unknown": True})

    def test_resolve_checkpoint_path(self) -> None:
        self.assertEqual(
            config.RunConfig(output_dir="out").resolve_checkpoint_path(),
            Path("out") / config.DEFAULT_CHECKPOINT_FILENAME,
        )
        self.assertEqual(
            config.RunConfig(checkpoint="custom/model.pt").resolve_checkpoint_path(),
            Path("custom/model.pt"),
        )

    def test_config_is_frozen(self) -> None:
        with self.assertRaises(AttributeError):
            config.RunConfig().seed = 1  # type: ignore[misc]


class SetSeedTests(unittest.TestCase):
    def test_returns_validated_seed(self) -> None:
        self.assertEqual(seed.set_seed(11), 11)
        self.assertEqual(seed.set_seed(), config.DEFAULT_SEED)

    def test_same_seed_reproduces_python_random(self) -> None:
        seed.set_seed(123)
        first = [random.random() for _ in range(5)]
        seed.set_seed(123)
        second = [random.random() for _ in range(5)]
        self.assertEqual(first, second)

    def test_different_seed_changes_stream(self) -> None:
        seed.set_seed(1)
        first = random.random()
        seed.set_seed(2)
        self.assertNotEqual(first, random.random())

    def test_deterministic_flag_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            seed.set_seed(0, deterministic="yes")  # type: ignore[arg-type]

    def test_rejects_invalid_seed(self) -> None:
        with self.assertRaises(errors.ConfigError):
            seed.set_seed(-1)
        with self.assertRaises(errors.ConfigError):
            seed.set_seed(config.MAX_SEED + 1)
        with self.assertRaises(TypeError):
            seed.set_seed("0")


class SeedWorkerTests(unittest.TestCase):
    def test_rejects_invalid_worker_id(self) -> None:
        for value in (-1, "0", 1.5, None, True):
            with self.subTest(value=value):
                with self.assertRaises((TypeError, ValueError)):
                    seed.seed_worker(value)

    def test_worker_seed_is_reproducible_with_torch(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch 가 설치되어 있지 않아 워커 시드 재현성 테스트를 건너뜁니다.")

        torch.manual_seed(11)
        seed.seed_worker(0)
        first = [random.random() for _ in range(3)]
        torch.manual_seed(11)
        seed.seed_worker(0)
        second = [random.random() for _ in range(3)]
        self.assertEqual(first, second)

    def test_different_workers_get_different_streams(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch 가 설치되어 있지 않아 워커 시드 분기 테스트를 건너뜁니다.")

        torch.manual_seed(11)
        seed.seed_worker(0)
        first = random.random()
        torch.manual_seed(11)
        seed.seed_worker(1)
        self.assertNotEqual(first, random.random())


class CheckpointIoValidationTests(unittest.TestCase):
    class _DummyModule:
        def load_state_dict(self, state, strict: bool = True):  # pragma: no cover - 호출 금지
            raise AssertionError("검증 단계에서 걸러져야 합니다.")

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmpdir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_result_summary(self) -> None:
        result = io.CheckpointLoadResult(path=Path("m.pt"), metadata={"epoch": 1})
        self.assertTrue(result.is_exact_match)
        self.assertEqual(result.to_dict()["path"], "m.pt")
        partial = io.CheckpointLoadResult(
            path=Path("m.pt"), missing_keys=("a",), unexpected_keys=("b",)
        )
        self.assertFalse(partial.is_exact_match)

    def test_load_requires_module(self) -> None:
        for value in (object(), "not a module", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    io.load_checkpoint(value, self.tmpdir / "m.pt")

    def test_load_validates_strict(self) -> None:
        with self.assertRaises(TypeError):
            io.load_checkpoint(self._DummyModule(), self.tmpdir / "m.pt", strict="yes")

    def test_load_validates_device(self) -> None:
        with self.assertRaises(errors.ConfigError):
            io.load_checkpoint(self._DummyModule(), self.tmpdir / "m.pt", device="tpu")
        with self.assertRaises(TypeError):
            io.load_checkpoint(self._DummyModule(), self.tmpdir / "m.pt", device=0)

    def test_load_rejects_empty_path(self) -> None:
        with self.assertRaises(errors.CheckpointError):
            io.load_checkpoint(self._DummyModule(), "   ")

    def test_load_missing_file_raises(self) -> None:
        missing = self.tmpdir / "missing.pt"
        try:
            import torch  # noqa: F401
        except ImportError:
            # torch 가 없으면 파일 존재 여부보다 ImportError 가 먼저 드러난다.
            with self.assertRaises(ImportError):
                io.load_checkpoint(self._DummyModule(), missing)
            return
        with self.assertRaises(FileNotFoundError):
            io.load_checkpoint(self._DummyModule(), self.tmpdir / "missing.pt")

    def test_save_requires_module_or_mapping(self) -> None:
        for value in (123, None, [("a", 1)], "state"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    io.save_checkpoint(value, self.tmpdir / "m.pt")


class CheckpointRoundTripTests(unittest.TestCase):
    """torch 가 있을 때만 실제 저장/불러오기 왕복을 검증한다."""

    def setUp(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch 가 설치되어 있지 않아 checkpoint 왕복 테스트를 건너뜁니다.")
        self.torch = torch
        self._tmp = tempfile.TemporaryDirectory()
        self.tmpdir = Path(self._tmp.name)

    def tearDown(self) -> None:
        if hasattr(self, "_tmp"):
            self._tmp.cleanup()

    def test_module_round_trip(self) -> None:
        torch = self.torch
        torch.manual_seed(0)
        model = torch.nn.Linear(4, 2)
        path = io.save_checkpoint(model, self.tmpdir / "linear.pt", metadata={"epoch": 3})
        self.assertTrue(path.is_file())

        reloaded = torch.nn.Linear(4, 2)
        with torch.no_grad():
            reloaded.weight.zero_()
            reloaded.bias.zero_()
        result = io.load_checkpoint(reloaded, path, device="cpu")
        self.assertTrue(result.is_exact_match)
        self.assertEqual(result.metadata["epoch"], 3)
        self.assertEqual(result.path, path.resolve())
        with torch.no_grad():
            self.assertTrue(torch.equal(model.weight, reloaded.weight))
            self.assertTrue(torch.equal(model.bias, reloaded.bias))

    def test_non_strict_load_reports_mismatched_keys(self) -> None:
        torch = self.torch
        saved = {"a.weight": torch.ones(2, 2), "a.bias": torch.zeros(2)}
        path = io.save_checkpoint(saved, self.tmpdir / "prefixed.pt")
        result = io.load_checkpoint(torch.nn.Linear(2, 2), path, strict=False)
        self.assertFalse(result.is_exact_match)
        self.assertEqual(set(result.missing_keys), {"weight", "bias"})
        self.assertEqual(set(result.unexpected_keys), {"a.weight", "a.bias"})

    def test_metadata_defaults_to_empty(self) -> None:
        torch = self.torch
        model = torch.nn.Linear(2, 2)
        path = checkpoint.save_state_dict(self.tmpdir / "plain.pt", model.state_dict())
        result = io.load_checkpoint(torch.nn.Linear(2, 2), path)
        self.assertEqual(dict(result.metadata), {})
        self.assertTrue(result.is_exact_match)

    def test_payload_contains_state_and_metadata(self) -> None:
        torch = self.torch
        model = torch.nn.Linear(2, 2)
        path = checkpoint.save_state_dict(
            self.tmpdir / "m.pt", model.state_dict(), metadata={"seed": 5}
        )
        state, metadata = checkpoint.load_checkpoint_payload(path)
        self.assertEqual(metadata, {"seed": 5})
        self.assertEqual(set(state), set(model.state_dict()))
        self.assertEqual(dict(checkpoint.load_state_dict(path)), dict(state))

    def test_strict_load_with_wrong_module_raises(self) -> None:
        torch = self.torch
        path = io.save_checkpoint(
            {"a.weight": torch.ones(2, 2)}, self.tmpdir / "wrong.pt"
        )
        with self.assertRaises(RuntimeError):
            io.load_checkpoint(torch.nn.Linear(2, 2), path)


class TensorChecksWithoutTorchTests(unittest.TestCase):
    """torch 없이도 실행 가능한 오류 경로만 확인한다."""

    def test_same_device_requires_pairs(self) -> None:
        with self.assertRaises(ValueError):
            tensor_checks.ensure_same_device()

    def test_modules_are_importable_without_torch(self) -> None:
        for module in (errors, validation, config, seed, checkpoint, io, tensor_checks):
            with self.subTest(module=module.__name__):
                self.assertIsNotNone(module)


if __name__ == "__main__":
    unittest.main()
