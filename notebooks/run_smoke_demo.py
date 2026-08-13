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


def build_parser() -> argparse.ArgumentParser:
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
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"난수 시드 (기본: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--device",
        default=DEFAULT_DEVICE_SPEC,
        help=f"실행 device: auto|cpu|cuda|cuda:N (기본: {DEFAULT_DEVICE_SPEC})",
    )
    parser.add_argument(
        "--save-checkpoint",
        default=None,
        help="tiny ResNet checkpoint 를 저장할 경로 (선택)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    forwarded = [
        "smoke",
        "--model",
        args.model,
        "--vision",
        args.vision,
        "--seed",
        str(args.seed),
        "--device",
        args.device,
    ]
    if args.save_checkpoint is not None:
        forwarded += ["--save-checkpoint", args.save_checkpoint]
    return cli_main(forwarded)


if __name__ == "__main__":
    raise SystemExit(main())
