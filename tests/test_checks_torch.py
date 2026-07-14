"""입력 텐서 dtype/device 검증과 checkpoint 입출력 테스트.

torch 가 설치되어 있지 않은 환경에서는 모든 테스트를 자동으로 skip 합니다.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

try:  # pragma: no cover - 환경 의존
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover - 환경 의존
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

requires_torch = unittest.skipUnless(HAS_TORCH, "torch 가 설치되어 있지 않습니다.")


def _tiny_clip():
    from clip_pytorch import CLIP

    return CLIP(
        embed_dim=8,
        image_resolution=32,
        vision_layers=(1, 1, 1, 1),
        vision_width=4,
        vision_patch_size=None,
        context_length=8,
        vocab_size=16,
        transformer_width=16,
        transformer_heads=2,
        transformer_layers=1,
    )


@requires_torch
class TensorCheckTests(unittest.TestCase):
    def test_ensure_tensor(self) -> None:
        from clip_pytorch import InputError, ensure_tensor

        x = torch.zeros(2, 3)
        self.assertIs(ensure_tensor("x", x, ndim=2), x)
        with self.assertRaises(TypeError) as ctx:
            ensure_tensor("x", [[1, 2]], ndim=2)
        self.assertIn("torch.Tensor", str(ctx.exception))
        with self.assertRaises(InputError):
            ensure_tensor("x", x, ndim=3)

    def test_ensure_floating_tensor(self) -> None:
        from clip_pytorch import ensure_floating_tensor

        self.assertIsNotNone(ensure_floating_tensor("x", torch.randn(2, 3)))
        for tensor in (
            torch.zeros(2, 3, dtype=torch.long),
            torch.zeros(2, 3, dtype=torch.bool),
            torch.zeros(2, 3, dtype=torch.complex64),
        ):
            with self.subTest(dtype=tensor.dtype):
                with self.assertRaises(TypeError) as ctx:
                    ensure_floating_tensor("x", tensor)
                self.assertIn("실수 dtype", str(ctx.exception))

    def test_ensure_token_tensor(self) -> None:
        from clip_pytorch import ensure_token_tensor

        tokens = torch.zeros(2, 4, dtype=torch.long)
        self.assertIs(ensure_token_tensor("text", tokens), tokens)
        with self.assertRaises(TypeError):
            ensure_token_tensor("text", torch.zeros(2, 4))
        with self.assertRaises(TypeError):
            ensure_token_tensor("text", torch.zeros(2, 4, dtype=torch.bool))
        with self.assertRaises(ValueError):
            ensure_token_tensor("text", torch.zeros(4, dtype=torch.long))

    def test_ensure_same_device(self) -> None:
        from clip_pytorch import InputError, ensure_same_device

        device = ensure_same_device(
            ("a", torch.zeros(2)), ("b", torch.zeros(3))
        )
        self.assertEqual(device, torch.device("cpu"))
        with self.assertRaises(InputError):
            ensure_same_device(
                ("a", torch.zeros(2, device="cpu")),
                ("b", torch.zeros(2, device="meta")),
            )
        with self.assertRaises(TypeError):
            ensure_same_device(("a", [[1.0]]))

    def test_resolve_device(self) -> None:
        from clip_pytorch import ConfigError, resolve_device

        self.assertEqual(resolve_device("cpu"), torch.device("cpu"))
        self.assertEqual(resolve_device("  CPU "), torch.device("cpu"))
        self.assertEqual(resolve_device(torch.device("cpu")), torch.device("cpu"))
        default = resolve_device(None)
        self.assertIn(default.type, {"cpu", "cuda"})
        self.assertEqual(resolve_device("auto"), default)

        with self.assertRaises(ConfigError):
            resolve_device("")
        with self.assertRaises(ConfigError):
            resolve_device("not-a-device")
        if not torch.cuda.is_available():
            with self.assertRaises(ConfigError):
                resolve_device("cuda")
        with self.assertRaises(TypeError):
            resolve_device(0)


@requires_torch
class ModelInputDtypeTests(unittest.TestCase):
    def test_clip_rejects_wrong_dtypes(self) -> None:
        from clip_pytorch import InputError

        model = _tiny_clip()
        with self.assertRaises(TypeError):
            model.encode_image(torch.zeros(2, 3, 32, 32, dtype=torch.long))
        with self.assertRaises(TypeError):
            model.encode_text(torch.zeros(2, 8))  # 실수 텐서는 토큰이 아님
        with self.assertRaises(InputError):
            model.encode_text(torch.zeros(2, 4, dtype=torch.long))

    def test_clip_rejects_cross_device_inputs(self) -> None:
        from clip_pytorch import InputError

        model = _tiny_clip()
        with self.assertRaises(InputError):
            model(torch.zeros(2, 3, 32, 32, device="meta"), torch.zeros(2, 8, dtype=torch.long))

    def test_resnet_and_transformer_reject_integer_input(self) -> None:
        from clip_pytorch import ResNet18, Transformer

        with self.assertRaises(TypeError):
            ResNet18(num_classes=3)(torch.zeros(1, 3, 64, 64, dtype=torch.long))
        with self.assertRaises(TypeError):
            Transformer(width=16, layers=1, heads=2)(torch.zeros(4, 2, 16, dtype=torch.long))


@requires_torch
class CheckpointIOTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmpdir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_save_and_load_roundtrip(self) -> None:
        from clip_pytorch import load_state_dict, save_state_dict

        state = {"w": torch.arange(3.0), "b": torch.zeros(3)}
        path = self.tmpdir / "nested" / "model.pt"
        saved = save_state_dict(path, state, metadata={"epoch": 1})
        self.assertTrue(saved.is_file())
        loaded = load_state_dict(saved)
        self.assertEqual(set(loaded), {"w", "b"})
        self.assertTrue(torch.equal(loaded["w"], state["w"]))

        raw = torch.load(saved)
        self.assertEqual(raw["metadata"], {"epoch": 1})

    def test_load_rejects_bad_payload(self) -> None:
        from clip_pytorch import CheckpointError, load_state_dict

        path = self.tmpdir / "bad.pt"
        torch.save({"state_dict": {"w": [1.0, 2.0]}}, path)
        with self.assertRaises(CheckpointError):
            load_state_dict(path)

        torch.save({"state_dict": {}}, path)
        with self.assertRaises(CheckpointError):
            load_state_dict(path)

    def test_save_rejects_bad_state_dict(self) -> None:
        from clip_pytorch import CheckpointError, save_state_dict

        with self.assertRaises(CheckpointError):
            save_state_dict(self.tmpdir / "x.pt", {"w": 1.0})
        with self.assertRaises(CheckpointError):
            save_state_dict(self.tmpdir / "x.pt", {})
        with self.assertRaises(CheckpointError):
            save_state_dict(self.tmpdir / "x.pt", {"w": torch.zeros(1)}, metadata=[1])

    def test_load_model_state(self) -> None:
        from clip_pytorch import load_model_state, save_state_dict

        model = torch.nn.Linear(3, 2)
        path = save_state_dict(self.tmpdir / "linear.pt", model.state_dict())
        other = torch.nn.Linear(3, 2)
        load_model_state(other, path)
        self.assertTrue(torch.allclose(model.weight, other.weight))

        with self.assertRaises(TypeError):
            load_model_state(object(), path)
        with self.assertRaises(TypeError):
            load_model_state(other, path, strict="yes")  # type: ignore[arg-type]
        with self.assertRaises(FileNotFoundError):
            load_model_state(other, self.tmpdir / "missing.pt")


if __name__ == "__main__":
    unittest.main()
