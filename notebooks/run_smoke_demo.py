"""노트북과 같은 내용을 스크립트로 실행하는 smoke demo.

Jupyter 없이도 패키지가 정상 동작하는지 빠르게 확인할 수 있습니다.
실제 데모 구현은 :mod:`clip_pytorch.cli` 에 있고, 이 스크립트는 CLI 인자를
그대로 넘기는 얇은 래퍼입니다. torch 가 설치되어 있지 않으면 안내 메시지를
출력하고 종료합니다.

Usage
-----
    python notebooks/run_smoke_demo.py
    python notebooks/run_smoke_demo.py --model resnet
    python notebooks/run_smoke_demo.py --model clip --vision vit
    python notebooks/run_smoke_demo.py --seed 7 --device cpu
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clip_pytorch.cli import main as cli_main  # noqa: E402  (sys.path 설정 이후 import)
from clip_pytorch.common.config import DEFAULT_DEVICE_SPEC, DEFAULT_SEED  # noqa: E402

__all__ = ["build_parser", "main"]


    x = torch.randn(2, 3, 224, 224)
    for name, builder in (("ResNet18", ResNet18), ("ResNet50", ResNet50)):
        model = builder(num_classes=10).eval()
        with torch.no_grad():
            out = model(x)
        params = sum(p.numel() for p in model.parameters())
        print(f"{name}: output={tuple(out.shape)} params={params:,}")

    small = ResNet(BasicBlock, [1, 1, 1, 1], num_classes=5).eval()
    with torch.no_grad():
        print("small:", tuple(small(x[:1]).shape))


def _build_tiny_clip(vision: str) -> "object":
    from clip_pytorch import CLIP

    common = dict(
        embed_dim=32,
        image_resolution=32,
        context_length=16,
        vocab_size=128,
        transformer_width=32,
        transformer_heads=2,
        transformer_layers=1,
    )
    if vision == "resnet":
        return CLIP(
            vision_layers=(1, 1, 1, 1),
            vision_width=4,
            vision_patch_size=None,
            **common,
        )
    return CLIP(
        vision_layers=1,
        vision_width=64,
        vision_patch_size=8,
        **common,
    )


def run_clip_demo(vision: str) -> None:
    import torch

    model = _build_tiny_clip(vision)
    model.eval()

    images = torch.randn(2, 3, 32, 32)
    texts = torch.randint(0, 128, (2, 16))

    with torch.no_grad():
        logits_per_image, logits_per_text = model(images, texts)

    print(f"vision encoder : {type(model.visual).__name__}")
    print(f"image features : {tuple(model.encode_image(images).shape)}")
    print(f"text features  : {tuple(model.encode_text(texts).shape)}")
    print(f"logits_per_image: {tuple(logits_per_image.shape)}")
    print(f"logits_per_text : {tuple(logits_per_text.shape)}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="clip_pytorch smoke demo")
    parser.add_argument(
        "--model",
        choices=("all", "resnet", "clip"),
        default="all",
        help="실행할 데모 (기본: all)",
    )
    parser.add_argument(
        "--vision",
        choices=("resnet", "vit"),
        default="resnet",
        help="CLIP 데모에 사용할 vision encoder (기본: resnet)",
    )
    args = parser.parse_args(argv)

    try:
        import torch  # noqa: F401
    except ImportError:
        print("torch 가 설치되어 있지 않아 데모를 건너뜁니다. `pip install -r requirements.txt`")
        return 0

    torch.manual_seed(0)

    if args.model in ("all", "resnet"):
        run_resnet_demo()
    if args.model in ("all", "clip"):
        run_clip_demo(args.vision)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
