"""모델/공통 유틸리티 동작 및 경계값 테스트.

torch 가 설치되어 있지 않은 환경에서는 모든 테스트를 자동으로 skip 합니다.
"""

from __future__ import annotations

import sys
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


def _tiny_clip_with_resnet():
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


def _tiny_clip_with_vit():
    from clip_pytorch import CLIP

    return CLIP(
        embed_dim=8,
        image_resolution=32,
        vision_layers=1,
        vision_width=64,
        vision_patch_size=8,
        context_length=8,
        vocab_size=16,
        transformer_width=16,
        transformer_heads=2,
        transformer_layers=1,
    )


@requires_torch
class CommonUtilityTests(unittest.TestCase):
    def test_build_causal_mask(self) -> None:
        from clip_pytorch.common import build_causal_mask

        mask = build_causal_mask(4)
        self.assertEqual(tuple(mask.shape), (4, 4))
        for i in range(4):
            for j in range(4):
                expected = float("-inf") if j > i else 0.0
                self.assertEqual(float(mask[i, j]), expected)

    def test_build_causal_mask_validation(self) -> None:
        from clip_pytorch.common import build_causal_mask

        with self.assertRaises(ValueError):
            build_causal_mask(0)
        with self.assertRaises(TypeError):
            build_causal_mask("4")  # type: ignore[arg-type]

    def test_normalize_l2_handles_zero_vector(self) -> None:
        from clip_pytorch.common import normalize_l2

        out = normalize_l2(torch.zeros(2, 4))
        self.assertTrue(bool(torch.isfinite(out).all()))
        vec = torch.tensor([[3.0, 4.0]])
        self.assertTrue(torch.allclose(normalize_l2(vec), torch.tensor([[0.6, 0.8]])))

    def test_normalize_l2_eps_validation(self) -> None:
        from clip_pytorch.common import normalize_l2

        with self.assertRaises(ValueError):
            normalize_l2(torch.zeros(2, 4), eps=0.0)

    def test_cosine_similarity_matrix(self) -> None:
        from clip_pytorch.common import cosine_similarity_matrix

        image_features = torch.eye(2)
        text_features = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        sim = cosine_similarity_matrix(image_features, text_features)
        self.assertEqual(tuple(sim.shape), (2, 3))
        self.assertAlmostEqual(float(sim[0, 0]), 1.0, places=6)
        self.assertAlmostEqual(float(sim[0, 1]), 0.0, places=6)
        self.assertAlmostEqual(float(sim[0, 2]), 2 ** -0.5, places=6)

        scaled = cosine_similarity_matrix(
            image_features, text_features, logit_scale=torch.tensor(10.0)
        )
        self.assertAlmostEqual(float(scaled[0, 0]), 10.0, places=5)

    def test_cosine_similarity_matrix_validation(self) -> None:
        from clip_pytorch.common import cosine_similarity_matrix

        with self.assertRaises(ValueError):
            cosine_similarity_matrix(torch.zeros(2, 3, 4), torch.zeros(2, 4))
        with self.assertRaises(ValueError):
            cosine_similarity_matrix(torch.zeros(2, 4), torch.zeros(2, 5))


@requires_torch
class ResNetTests(unittest.TestCase):
    def test_basicblock_resnet_forward_shape(self) -> None:
        from clip_pytorch import BasicBlock, ResNet

        model = ResNet(BasicBlock, [1, 1, 1, 1], num_classes=5).eval()
        with torch.no_grad():
            out = model(torch.randn(2, 3, 64, 64))
        self.assertEqual(tuple(out.shape), (2, 5))

    def test_bottleneck_resnet_forward_shape(self) -> None:
        from clip_pytorch import Bottleneck, ResNet

        model = ResNet(Bottleneck, [1, 1, 1, 1], num_classes=6, num_channels=1).eval()
        with torch.no_grad():
            out = model(torch.randn(2, 1, 64, 64))
        self.assertEqual(tuple(out.shape), (2, 6))

    def test_factories_and_aliases(self) -> None:
        from clip_pytorch import ResNet18, ResNet50, resnet18, resnet50

        self.assertIs(resnet18, ResNet18)
        self.assertIs(resnet50, ResNet50)
        self.assertEqual(ResNet18(num_classes=7).fc.out_features, 7)
        self.assertEqual(ResNet50(num_classes=3).fc.out_features, 3)

    def test_invalid_configuration_raises(self) -> None:
        from clip_pytorch import BasicBlock, ResNet, ResNet18

        with self.assertRaises(ValueError):
            ResNet(BasicBlock, [1, 1, 1], num_classes=5)
        with self.assertRaises(ValueError):
            ResNet(BasicBlock, [1, 0, 1, 1], num_classes=5)
        with self.assertRaises(TypeError):
            ResNet(BasicBlock, [1, "x", 1, 1], num_classes=5)
        with self.assertRaises(ValueError):
            ResNet18(num_classes=0)

    def test_forward_rejects_bad_input(self) -> None:
        from clip_pytorch import BasicBlock, ResNet

        model = ResNet(BasicBlock, [1, 1, 1, 1], num_classes=5)
        with self.assertRaises(ValueError):
            model(torch.randn(2, 3, 64))
        with self.assertRaises(ValueError):
            model(torch.randn(2, 1, 64, 64))


@requires_torch
class TransformerTests(unittest.TestCase):
    def test_forward_shape(self) -> None:
        from clip_pytorch import Transformer

        transformer = Transformer(width=16, layers=2, heads=4)
        x = torch.randn(5, 2, 16)
        out = transformer(x)
        self.assertEqual(tuple(out.shape), (5, 2, 16))

    def test_causal_mask_blocks_future_tokens(self) -> None:
        from clip_pytorch import Transformer, build_causal_mask

        torch.manual_seed(0)
        transformer = Transformer(
            width=8, layers=1, heads=2, attn_mask=build_causal_mask(4)
        ).eval()
        x = torch.randn(4, 1, 8)
        with torch.no_grad():
            base = transformer(x)
            changed = x.clone()
            changed[3] += 10.0  # 마지막 토큰만 바꿔도 앞선 토큰 출력은 그대로여야 함
            out = transformer(changed)
        self.assertTrue(torch.allclose(base[:3], out[:3], atol=1e-5))
        self.assertFalse(torch.allclose(base[3], out[3]))

    def test_invalid_configuration_and_input(self) -> None:
        from clip_pytorch import ResidualAttentionBlock, Transformer

        with self.assertRaises(ValueError):
            Transformer(width=16, layers=2, heads=0)
        with self.assertRaises(ValueError):
            Transformer(width=16, layers=2, heads=3)
        with self.assertRaises(ValueError):
            ResidualAttentionBlock(d_model=10, n_head=3)

        transformer = Transformer(width=16, layers=1, heads=2)
        with self.assertRaises(ValueError):
            transformer(torch.randn(4, 2))
        with self.assertRaises(ValueError):
            transformer(torch.randn(4, 2, 8))


@requires_torch
class CLIPTests(unittest.TestCase):
    def test_resnet_clip_forward(self) -> None:
        from clip_pytorch import ModifiedResNet

        model = _tiny_clip_with_resnet().eval()
        self.assertIsInstance(model.visual, ModifiedResNet)
        images = torch.randn(2, 3, 32, 32)
        texts = torch.randint(0, 16, (2, 8))
        with torch.no_grad():
            logits_per_image, logits_per_text = model(images, texts)
            image_features = model.encode_image(images)
            text_features = model.encode_text(texts)

        self.assertEqual(tuple(logits_per_image.shape), (2, 2))
        self.assertEqual(tuple(logits_per_text.shape), (2, 2))
        self.assertTrue(torch.allclose(logits_per_image, logits_per_text.t()))
        self.assertEqual(tuple(image_features.shape), (2, 8))
        self.assertEqual(tuple(text_features.shape), (2, 8))
        self.assertAlmostEqual(float(model.logit_scale.exp()), 1 / 0.07, places=5)

    def test_vit_clip_forward(self) -> None:
        from clip_pytorch import VisionTransformer

        model = _tiny_clip_with_vit().eval()
        self.assertIsInstance(model.visual, VisionTransformer)
        images = torch.randn(2, 3, 32, 32)
        texts = torch.randint(0, 16, (2, 8))
        with torch.no_grad():
            logits_per_image, logits_per_text = model(images, texts)
        self.assertEqual(tuple(logits_per_image.shape), (2, 2))
        self.assertEqual(tuple(logits_per_text.shape), (2, 2))

    def test_build_attention_mask_matches_common(self) -> None:
        from clip_pytorch import build_causal_mask

        model = _tiny_clip_with_resnet()
        mask = model.build_attention_mask()
        self.assertEqual(tuple(mask.shape), (8, 8))
        self.assertTrue(torch.equal(mask, build_causal_mask(8)))

    def test_encode_text_validation(self) -> None:
        model = _tiny_clip_with_resnet()
        with self.assertRaises(ValueError):
            model.encode_text(torch.zeros(2, 4, dtype=torch.long))  # 길이 불일치
        with self.assertRaises(ValueError):
            model.encode_text(torch.full((2, 8), 16, dtype=torch.long))  # vocab 범위 밖
        with self.assertRaises(ValueError):
            model.encode_text(torch.full((2, 8), -1, dtype=torch.long))  # 음수 ID
        with self.assertRaises(ValueError):
            model.encode_text(torch.zeros(8, dtype=torch.long))  # 1차원

    def test_forward_validation(self) -> None:
        model = _tiny_clip_with_resnet()
        images = torch.randn(2, 3, 32, 32)
        texts = torch.zeros(2, 8, dtype=torch.long)
        with self.assertRaises(ValueError):
            model(torch.randn(2, 3, 16, 16), texts)  # 해상도 불일치
        with self.assertRaises(ValueError):
            model(images, torch.zeros(3, 8, dtype=torch.long))  # batch 불일치
        with self.assertRaises(ValueError):
            model(torch.randn(2, 32, 32), texts)  # image 3차원

    def test_invalid_configuration_raises(self) -> None:
        from clip_pytorch import CLIP

        common = dict(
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
        with self.assertRaises(ValueError):
            CLIP(**{**common, "embed_dim": 0})
        with self.assertRaises(ValueError):
            CLIP(**{**common, "vision_layers": (1, 1, 1)})
        with self.assertRaises(ValueError):
            CLIP(**{**common, "vision_width": 1})  # vision_heads == 0
        with self.assertRaises(ValueError):
            CLIP(**{**common, "vision_layers": 1, "vision_width": 64, "vision_patch_size": None})
        with self.assertRaises(ValueError):
            CLIP(**{**common, "transformer_layers": 0})

    def test_modified_resnet_and_attention_pool(self) -> None:
        from clip_pytorch import AttentionPool2d, ModifiedResNet

        with self.assertRaises(ValueError):
            ModifiedResNet(layers=(1, 1, 1), output_dim=8, heads=2, input_resolution=32, width=4)
        with self.assertRaises(ValueError):
            ModifiedResNet(
                layers=(1, 1, 1, 1), output_dim=8, heads=2, input_resolution=32, width=3
            )
        with self.assertRaises(ValueError):
            ModifiedResNet(
                layers=(1, 1, 1, 1), output_dim=8, heads=2, input_resolution=48, width=4
            )
        with self.assertRaises(ValueError):
            AttentionPool2d(spacial_dim=2, embed_dim=10, num_heads=3)

        pool = AttentionPool2d(spacial_dim=2, embed_dim=8, num_heads=2, output_dim=5)
        with torch.no_grad():
            out = pool(torch.randn(3, 8, 2, 2))
        self.assertEqual(tuple(out.shape), (3, 5))
        with self.assertRaises(ValueError):
            pool(torch.randn(3, 8, 3, 3))  # feature map 크기 불일치
        with self.assertRaises(ValueError):
            pool(torch.randn(3, 4, 2, 2))  # channel 불일치

        modified = ModifiedResNet(
            layers=(1, 1, 1, 1), output_dim=8, heads=2, input_resolution=32, width=4
        ).eval()
        with torch.no_grad():
            out = modified(torch.randn(2, 3, 32, 32))
        self.assertEqual(tuple(out.shape), (2, 8))
        with self.assertRaises(ValueError):
            modified(torch.randn(2, 3, 16, 16))

    def test_vision_transformer_validation(self) -> None:
        from clip_pytorch import VisionTransformer

        with self.assertRaises(ValueError):
            VisionTransformer(
                input_resolution=30, patch_size=8, width=16, layers=1, heads=2, output_dim=8
            )
        vit = VisionTransformer(
            input_resolution=32, patch_size=8, width=16, layers=1, heads=2, output_dim=8
        ).eval()
        with torch.no_grad():
            out = vit(torch.randn(2, 3, 32, 32))
        self.assertEqual(tuple(out.shape), (2, 8))
        with self.assertRaises(ValueError):
            vit(torch.randn(2, 3, 16, 16))
        with self.assertRaises(ValueError):
            vit(torch.randn(2, 3, 32))


if __name__ == "__main__":
    unittest.main()
