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
