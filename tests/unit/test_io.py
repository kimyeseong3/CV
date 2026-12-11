"""checkpoint 경로 검증과 ``clip_pytorch.common.io`` 경계값 단위 테스트.

torch 가 필요한 저장/불러오기 왕복과 payload 오류는 ``requires_torch`` 로
감싸 torch 미설치 환경에서는 자동 skip 하고, torch 없이도 실행 가능한
경로/인자 검증은 항상 실행합니다.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent.parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from _support import load_common  # noqa: E402

errors = load_common("errors")
checkpoint = load_common("checkpoint")
io = load_common("io")

try:  # pragma: no cover - 환경 의존
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover - 환경 의존
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

requires_torch = unittest.skipUnless(HAS_TORCH, "torch 가 설치되어 있지 않습니다.")


class _StrPathLike(os.PathLike):
    def __init__(self, value: str) -> None:
        self._value = value

    def __fspath__(self) -> str:
        return self._value


class _BytesPathLike(os.PathLike):
    def __init__(self, value: bytes) -> None:
        self._value = value

    def __fspath__(self) -> bytes:
        return self._value


class EnsureCheckpointPathEdgeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmpdir = Path(self._tmp.name)
        self.file = self.tmpdir / "model.pt"
        self.file.write_bytes(b"stub")
        self.subdir = self.tmpdir / "checkpoints"
        self.subdir.mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_existing_file_and_str_pathlike_resolve_to_same_path(self) -> None:
        expected = self.file.resolve()
        self.assertEqual(checkpoint.ensure_checkpoint_path(self.file), expected)
        self.assertEqual(checkpoint.ensure_checkpoint_path(str(self.file)), expected)
        self.assertEqual(
            checkpoint.ensure_checkpoint_path(_StrPathLike(str(self.file))), expected
        )

    def test_missing_file_message_contains_name_and_absolute_path(self) -> None:
        missing = self.tmpdir / "missing.pt"
        with self.assertRaises(FileNotFoundError) as ctx:
            checkpoint.ensure_checkpoint_path(missing, name="weights")
        message = str(ctx.exception)
        self.assertIn("weights", message)
        self.assertIn("missing.pt", message)
        self.assertIn(str(missing.resolve()), message)

    def test_nonexistent_path_allowed_for_saving(self) -> None:
        new_path = self.tmpdir / "nested" / "deeper" / "new.pt"
        result = checkpoint.ensure_checkpoint_path(new_path, must_exist=False)
        self.assertEqual(result, new_path.resolve())
        self.assertTrue(result.is_absolute())
        self.assertFalse(result.exists())

    def test_directory_rejected_for_both_must_exist_modes(self) -> None:
        for must_exist in (True, False):
            with self.subTest(must_exist=must_exist):
                with self.assertRaises(errors.CheckpointError) as ctx:
                    checkpoint.ensure_checkpoint_path(self.subdir, must_exist=must_exist)
                message = str(ctx.exception)
                self.assertIn("checkpoint", message)
                self.assertIn("파일", message)
                self.assertIn("디렉터리", message)
                self.assertIn(str(self.subdir.resolve()), message)

    def test_empty_and_whitespace_paths_rejected(self) -> None:
        for value in ("", "   ", "\t\n"):
            with self.subTest(value=value):
                with self.assertRaises(errors.CheckpointError) as ctx:
                    checkpoint.ensure_checkpoint_path(value, must_exist=False)
                message = str(ctx.exception)
                self.assertIn("checkpoint", message)
                self.assertIn("비어", message)

    def test_nul_character_in_path_rejected(self) -> None:
        with self.assertRaises(errors.CheckpointError) as ctx:
            checkpoint.ensure_checkpoint_path("bad\x00model.pt", must_exist=False)
        message = str(ctx.exception)
        self.assertIn("checkpoint", message)
        self.assertIn("NUL", message)

    def test_non_string_pathlike_result_rejected_with_diagnostic(self) -> None:
        with self.assertRaises(errors.CheckpointError) as ctx:
            checkpoint.ensure_checkpoint_path(_BytesPathLike(b"model.pt"), must_exist=False)
        message = str(ctx.exception)
        self.assertIn("checkpoint", message)
        self.assertIn("bytes", message)
        self.assertIn("str", message)

    def test_non_path_types_rejected(self) -> None:
        for value in (None, 123, 1.5, ["model.pt"], {"path": "model.pt"}, b"model.pt"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError) as ctx:
                    checkpoint.ensure_checkpoint_path(value)  # type: ignore[arg-type]
                message = str(ctx.exception)
                self.assertIn("checkpoint", message)
                self.assertIn("str 또는 os.PathLike", message)
                self.assertIn(type(value).__name__, message)

    def test_must_exist_must_be_bool(self) -> None:
        for value in ("yes", 1, 0, None, [True]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError) as ctx:
                    checkpoint.ensure_checkpoint_path(
                        self.file, must_exist=value  # type: ignore[arg-type]
                    )
                message = str(ctx.exception)
                self.assertIn("must_exist", message)
                self.assertIn("bool", message)

    def test_custom_name_is_propagated_to_errors(self) -> None:
        with self.assertRaises(TypeError) as type_ctx:
            checkpoint.ensure_checkpoint_path(None, name="resume_from")  # type: ignore[arg-type]
        self.assertIn("resume_from", str(type_ctx.exception))

        with self.assertRaises(errors.CheckpointError) as empty_ctx:
            checkpoint.ensure_checkpoint_path("", name="resume_from", must_exist=False)
        self.assertIn("resume_from", str(empty_ctx.exception))


class CheckpointMaintenanceTests(unittest.TestCase):
    """torch 없이도 실행 가능한 검증 분기 테스트."""

    class _DummyModule:
        def load_state_dict(self, state, strict: bool = True):  # pragma: no cover - 호출 금지
            raise AssertionError("검증 단계에서 걸러져야 합니다.")

    class _BadStateDictModule:
        def state_dict(self):
            return [1, 2]

    class _NonCallableStateDictModule:
        state_dict = {"w": "not callable"}

    class _FakeDevice:
        type = "cpu"
        index = None

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmpdir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_load_checkpoint_requires_callable_load_state_dict(self) -> None:
        for module in (object(), "not a module", None, 123, {"load_state_dict": "nope"}):
            with self.subTest(module=module):
                with self.assertRaises(TypeError) as ctx:
                    io.load_checkpoint(module, self.tmpdir / "model.pt")
                message = str(ctx.exception)
                self.assertIn("module", message)
                self.assertIn("nn.Module", message)

    def test_load_checkpoint_strict_must_be_bool(self) -> None:
        for strict in (1, 0, "yes", None, [True]):
            with self.subTest(strict=strict):
                with self.assertRaises(TypeError) as ctx:
                    io.load_checkpoint(
                        self._DummyModule(),
                        self.tmpdir / "model.pt",
                        strict=strict,  # type: ignore[arg-type]
                    )
                message = str(ctx.exception)
                self.assertIn("strict", message)
                self.assertIn("bool", message)

    def test_load_checkpoint_rejects_invalid_device_specs(self) -> None:
        module = self._DummyModule()
        path = self.tmpdir / "model.pt"
        for spec in ("", "   ", "tpu", "cuda:x", "gpu:0"):
            with self.subTest(spec=spec):
                with self.assertRaises(errors.ConfigError) as ctx:
                    io.load_checkpoint(module, path, device=spec)
                self.assertIn("device", str(ctx.exception))
        for spec in (0, 1.5, ["cpu"], {"type": "cpu"}):
            with self.subTest(spec=spec):
                with self.assertRaises(TypeError) as ctx:
                    io.load_checkpoint(module, path, device=spec)
                self.assertIn("device", str(ctx.exception))

    def test_load_checkpoint_validates_map_location_strings(self) -> None:
        module = self._DummyModule()
        path = self.tmpdir / "model.pt"
        with self.assertRaises(errors.ConfigError) as ctx:
            io.load_checkpoint(module, path, map_location="tpu")
        message = str(ctx.exception)
        self.assertIn("map_location", message)
        self.assertIn("tpu", message)

    def test_load_checkpoint_validates_path_before_loading(self) -> None:
        module = self._DummyModule()
        with self.assertRaises(errors.CheckpointError):
            io.load_checkpoint(module, "   ")
        with self.assertRaises(errors.CheckpointError):
            io.load_checkpoint(module, "bad\x00path.pt")
        with self.assertRaises(errors.CheckpointError):
            io.load_checkpoint(module, self.tmpdir)  # 디렉터리
        with self.assertRaises(TypeError):
            io.load_checkpoint(module, 123)  # type: ignore[arg-type]

    def test_load_checkpoint_missing_file_raises_file_not_found(self) -> None:
        missing = self.tmpdir / "missing.pt"
        if not HAS_TORCH:
            # torch 가 없으면 경로 구문 검증 뒤 torch 의존 로딩 시점에 ImportError 가 난다.
            with self.assertRaises(ImportError):
                io.load_checkpoint(self._DummyModule(), missing)
            return
        with self.assertRaises(FileNotFoundError) as ctx:
            io.load_checkpoint(self._DummyModule(), missing)
        self.assertIn("missing.pt", str(ctx.exception))

    def test_map_location_normalization_and_type_errors(self) -> None:
        self.assertIsNone(io._map_location(None))
        self.assertEqual(io._map_location("cpu"), "cpu")
        self.assertEqual(io._map_location("  CPU  "), "cpu")
        self.assertEqual(io._map_location("CUDA:00"), "cuda:0")
        self.assertEqual(io._map_location("mps"), "mps")
        device = self._FakeDevice()
        self.assertIs(io._map_location(device), device)

        for spec in ("", "   ", "tpu", "cuda:", "cuda:x", "gpu:0"):
            with self.subTest(spec=spec):
                with self.assertRaises(errors.ConfigError) as ctx:
                    io._map_location(spec)
                self.assertIn("device", str(ctx.exception))
        with self.assertRaises(errors.ConfigError) as custom_ctx:
            io._map_location("tpu", name="map_location")
        self.assertIn("map_location", str(custom_ctx.exception))

        for spec in (0, 1.5, ["cpu"], {"type": "cpu"}, object()):
            with self.subTest(spec=spec):
                with self.assertRaises(TypeError) as ctx:
                    io._map_location(spec)
                message = str(ctx.exception)
                self.assertIn("device", message)
                self.assertIn("str 또는 torch.device", message)

    def test_save_checkpoint_target_type_validation(self) -> None:
        for target in (123, None, "state", [("a", 1)], object(), 1.5):
            with self.subTest(target=target):
                with self.assertRaises(TypeError) as ctx:
                    io.save_checkpoint(target, self.tmpdir / "model.pt")
                message = str(ctx.exception)
                self.assertIn("target", message)
                self.assertIn("nn.Module 또는 state_dict", message)

    def test_save_checkpoint_rejects_module_returning_non_mapping(self) -> None:
        with self.assertRaises(errors.CheckpointError) as ctx:
            io.save_checkpoint(self._BadStateDictModule(), self.tmpdir / "model.pt")
        message = str(ctx.exception)
        self.assertIn("module.state_dict()", message)
        self.assertIn("dict(str -> Tensor)", message)

    def test_checkpoint_load_result_defaults_and_serialization(self) -> None:
        first = io.CheckpointLoadResult(path=Path("a.pt"))
        second = io.CheckpointLoadResult(path=Path("b.pt"))
        first.metadata["epoch"] = 1
        self.assertEqual(dict(second.metadata), {})
        self.assertTrue(first.is_exact_match)

        result = io.CheckpointLoadResult(
            path=Path("m.pt"),
            metadata={"epoch": 2, "note": "ok"},
            missing_keys=("weight",),
            unexpected_keys=("extra",),
        )
        self.assertFalse(result.is_exact_match)
        payload = result.to_dict()
        self.assertEqual(payload["path"], "m.pt")
        self.assertEqual(payload["missing_keys"], ["weight"])
        self.assertEqual(payload["unexpected_keys"], ["extra"])
        payload["metadata"]["epoch"] = 99
        self.assertEqual(result.metadata["epoch"], 2)
        self.assertEqual(json.loads(json.dumps(result.to_dict()))["metadata"]["epoch"], 2)

    @unittest.skipIf(HAS_TORCH, "torch 미설치 환경 전용 오류 경로")
    def test_torch_dependent_functions_report_missing_torch(self) -> None:
        path = self.tmpdir / "model.pt"
        with self.assertRaises(ImportError) as save_ctx:
            checkpoint.save_state_dict(path, {"w": 1})
        self.assertIn("torch", str(save_ctx.exception))

        with self.assertRaises(ImportError) as load_ctx:
            checkpoint.load_state_dict(path)
        self.assertIn("torch", str(load_ctx.exception))

        with self.assertRaises(ImportError) as io_ctx:
            io.load_checkpoint(self._DummyModule(), path)
        self.assertIn("torch", str(io_ctx.exception))

        with self.assertRaises(ImportError) as auto_ctx:
            io._map_location("auto")
        self.assertIn("torch", str(auto_ctx.exception))


@requires_torch
class CheckpointTorchEdgeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmpdir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_map_location_auto_resolves_to_real_device(self) -> None:
        expected = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.assertEqual(io._map_location("auto"), expected)
        self.assertEqual(io._map_location(" AUTO "), expected)

    def test_load_missing_checkpoint_raises_file_not_found(self) -> None:
        missing = self.tmpdir / "missing.pt"
        with self.assertRaises(FileNotFoundError) as ctx:
            io.load_checkpoint(torch.nn.Linear(2, 2), missing)
        self.assertIn("missing.pt", str(ctx.exception))

    def test_load_corrupt_checkpoint_wrapped_as_checkpoint_error(self) -> None:
        path = self.tmpdir / "corrupt.pt"
        path.write_bytes(b"this is not a torch checkpoint")
        with self.assertRaises(errors.CheckpointError) as ctx:
            checkpoint.load_checkpoint_payload(path)
        message = str(ctx.exception)
        self.assertIn("checkpoint", message)
        self.assertIn("읽지 못했습니다", message)
        self.assertIn(str(path.resolve()), message)

    def test_load_checkpoint_payload_structure_errors(self) -> None:
        path = self.tmpdir / "payload.pt"

        torch.save({"state_dict": [1, 2]}, path)
        with self.assertRaises(errors.CheckpointError) as list_ctx:
            checkpoint.load_checkpoint_payload(path)
        self.assertIn("dict(str -> Tensor)", str(list_ctx.exception))

        torch.save({"state_dict": {"w": [1.0, 2.0]}}, path)
        with self.assertRaises(errors.CheckpointError) as value_ctx:
            checkpoint.load_state_dict(path)
        message = str(value_ctx.exception)
        self.assertIn("'w'", message)
        self.assertIn("Tensor", message)

        torch.save({"state_dict": {}}, path)
        with self.assertRaises(errors.CheckpointError) as empty_ctx:
            checkpoint.load_state_dict(path)
        self.assertIn("비어", str(empty_ctx.exception))

        torch.save({"state_dict": {"w": torch.zeros(1)}, "metadata": [1]}, path)
        with self.assertRaises(errors.CheckpointError) as meta_ctx:
            checkpoint.load_checkpoint_payload(path)
        message = str(meta_ctx.exception)
        self.assertIn("metadata", message)
        self.assertIn("dict", message)

        torch.save([1, 2, 3], path)
        with self.assertRaises(errors.CheckpointError):
            checkpoint.load_state_dict(path)

    def test_raw_state_dict_payload_is_supported(self) -> None:
        path = self.tmpdir / "raw.pt"
        torch.save({"w": torch.arange(3.0)}, path)
        state, metadata = checkpoint.load_checkpoint_payload(path)
        self.assertEqual(dict(metadata), {})
        self.assertEqual(set(state), {"w"})

    def test_save_state_dict_structure_errors(self) -> None:
        path = self.tmpdir / "out.pt"
        with self.assertRaises(errors.CheckpointError) as non_mapping:
            checkpoint.save_state_dict(path, [1, 2])  # type: ignore[arg-type]
        self.assertIn("dict(str -> Tensor)", str(non_mapping.exception))

        with self.assertRaises(errors.CheckpointError) as non_str_key:
            checkpoint.save_state_dict(path, {1: torch.zeros(1)})  # type: ignore[dict-item]
        message = str(non_str_key.exception)
        self.assertIn("key", message)
        self.assertIn("문자열", message)

        with self.assertRaises(errors.CheckpointError) as non_tensor:
            checkpoint.save_state_dict(path, {"w": 1.0})  # type: ignore[dict-item]
        message = str(non_tensor.exception)
        self.assertIn("'w'", message)
        self.assertIn("Tensor", message)

        with self.assertRaises(errors.CheckpointError) as empty:
            checkpoint.save_state_dict(path, {})
        self.assertIn("비어", str(empty.exception))

        with self.assertRaises(errors.CheckpointError) as meta_type:
            checkpoint.save_state_dict(path, {"w": torch.zeros(1)}, metadata=[1])  # type: ignore[arg-type]
        self.assertIn("metadata", str(meta_type.exception))

        with self.assertRaises(errors.CheckpointError) as meta_key:
            checkpoint.save_state_dict(path, {"w": torch.zeros(1)}, metadata={1: "x"})  # type: ignore[dict-item]
        message = str(meta_key.exception)
        self.assertIn("metadata", message)
        self.assertIn("key", message)

    def test_save_state_dict_path_errors(self) -> None:
        with self.assertRaises(errors.CheckpointError):
            checkpoint.save_state_dict("   ", {"w": torch.zeros(1)})
        with self.assertRaises(errors.CheckpointError):
            checkpoint.save_state_dict(self.tmpdir, {"w": torch.zeros(1)})
        with self.assertRaises(TypeError):
            checkpoint.save_state_dict(123, {"w": torch.zeros(1)})  # type: ignore[arg-type]

    def test_load_checkpoint_with_auto_device_and_map_location(self) -> None:
        model = torch.nn.Linear(3, 2)
        path = io.save_checkpoint(model, self.tmpdir / "nested" / "linear.pt", metadata={"epoch": 4})

        reloaded = torch.nn.Linear(3, 2)
        with torch.no_grad():
            reloaded.weight.zero_()
            reloaded.bias.zero_()
        result = io.load_checkpoint(reloaded, path, device="auto")
        self.assertTrue(result.is_exact_match)
        self.assertEqual(result.metadata["epoch"], 4)
        with torch.no_grad():
            self.assertTrue(torch.equal(model.weight, reloaded.weight))

        other = torch.nn.Linear(3, 2)
        result_mapped = io.load_checkpoint(other, path, map_location=" CPU ")
        self.assertTrue(result_mapped.is_exact_match)

    def test_load_checkpoint_strict_and_non_strict_mismatch(self) -> None:
        state = {"a.weight": torch.ones(2, 2), "a.bias": torch.zeros(2)}
        path = io.save_checkpoint(state, self.tmpdir / "prefixed.pt")

        with self.assertRaises(RuntimeError):
            io.load_checkpoint(torch.nn.Linear(2, 2), path, strict=True)

        result = io.load_checkpoint(torch.nn.Linear(2, 2), path, strict=False)
        self.assertFalse(result.is_exact_match)
        self.assertEqual(set(result.missing_keys), {"weight", "bias"})
        self.assertEqual(set(result.unexpected_keys), {"a.weight", "a.bias"})

    def test_save_checkpoint_module_and_invalid_arguments(self) -> None:
        model = torch.nn.Linear(2, 2)
        path = io.save_checkpoint(model, self.tmpdir / "m.pt")
        self.assertTrue(path.is_file())

        class BadModule:
            def state_dict(self):
                return [1, 2]

        with self.assertRaises(errors.CheckpointError):
            io.save_checkpoint(BadModule(), self.tmpdir / "bad.pt")
        with self.assertRaises(TypeError):
            io.save_checkpoint(123, self.tmpdir / "bad.pt")

    def test_load_checkpoint_rejects_bad_device_before_touching_file(self) -> None:
        path = self.tmpdir / "m.pt"
        torch.save({"w": torch.zeros(1)}, path)
        module = torch.nn.Linear(1, 1)
        with self.assertRaises(errors.ConfigError) as device_ctx:
            io.load_checkpoint(module, path, device="tpu")
        self.assertIn("device", str(device_ctx.exception))
        with self.assertRaises(errors.ConfigError) as map_ctx:
            io.load_checkpoint(module, path, map_location="not-a-device")
        self.assertIn("map_location", str(map_ctx.exception))
        with self.assertRaises(TypeError):
            io.load_checkpoint(module, path, device=1)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
