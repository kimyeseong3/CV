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
