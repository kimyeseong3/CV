"""노트북과 CLI 가 함께 쓰는 실행 진입점 (``python -m clip_pytorch.cli``).

서브커맨드
----------
- ``info``  : 버전 / 설치된 torch·numpy / 사용 가능한 device 출력
- ``smoke`` : ResNet + CLIP forward smoke demo (torch 미설치 시 안내 후 종료)
- ``train`` : 합성 데이터로 tiny ResNet 을 학습하고 checkpoint 저장 (``--resume`` 지원)

``torch`` 는 각 서브커맨드 실행 시점에만 import 하므로, CLI 파싱/도움말 출력에는
torch 가 필요 없습니다.

Examples
--------
    python -m clip_pytorch.cli info
    python -m clip_pytorch.cli smoke --model clip --vision vit
    python -m clip_pytorch.cli train --epochs 2 --batch-size 4 --seed 0
"""

from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from .common.checkpoint import ensure_checkpoint_path
from .common.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CHECKPOINT_FILENAME,
    DEFAULT_DEVICE_SPEC,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SEED,
    RunConfig,
    normalize_device_spec,
)
from .common.io import load_checkpoint, save_checkpoint
from .common.seed import set_seed

__all__ = [
    "build_parser",
    "build_tiny_clip",
    "main",
    "run_clip_smoke",
    "run_info",
    "run_resnet_smoke",
    "run_smoke",
    "run_tiny_training",
]

NUM_CLASSES = 10
TOY_IMAGE_SIZE = 32
SMOKE_IMAGE_SIZE = 224
SMOKE_CLIP_RESOLUTION = 32


def _import_torch() -> Any:
    """torch 를 지연 import 한다 (없으면 ImportError 를 그대로 올린다)."""
    import torch

    return torch


def _print_missing_torch() -> None:
    print(
        "torch 가 설치되어 있지 않아 데모를 건너뜁니다. "
        "`python -m pip install -r requirements.txt`"
    )


# ---------------------------------------------------------------------------
# 데모용 모델 구성
# ---------------------------------------------------------------------------
def build_tiny_clip(vision: str = "resnet") -> Any:
    """demo 용으로 아주 작은 ``CLIP`` 모델을 만든다.

    Parameters
    ----------
    vision:
        ``"resnet"`` 이면 ``ModifiedResNet``, ``"vit"`` 이면 ``VisionTransformer`` 백본.
    """
    from .clip import CLIP

    common = dict(
        embed_dim=32,
        image_resolution=SMOKE_CLIP_RESOLUTION,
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
    if vision == "vit":
        return CLIP(
            vision_layers=1,
            vision_width=64,
            vision_patch_size=8,
            **common,
        )
    raise ValueError(f"vision 은 'resnet' 또는 'vit' 여야 합니다. (got {vision!r})")


def _build_tiny_resnet() -> Any:
    from .resnet import BasicBlock, ResNet

    return ResNet(BasicBlock, [1, 1, 1, 1], num_classes=NUM_CLASSES)


# ---------------------------------------------------------------------------
# smoke 데모
# ---------------------------------------------------------------------------
def run_resnet_smoke(device: Optional[Any] = None) -> None:
    """ResNet18 / ResNet50 / 커스텀 ResNet forward 를 확인한다."""
    torch = _import_torch()
    from .common.tensor_checks import resolve_device
    from .resnet import BasicBlock, ResNet, ResNet18, ResNet50

    target = resolve_device(device)
    x = torch.randn(2, 3, SMOKE_IMAGE_SIZE, SMOKE_IMAGE_SIZE, device=target)

    for name, builder in (("ResNet18", ResNet18), ("ResNet50", ResNet50)):
        model = builder(num_classes=NUM_CLASSES).to(target).eval()
        with torch.no_grad():
            out = model(x)
        params = sum(p.numel() for p in model.parameters())
        print(f"{name}: output={tuple(out.shape)} params={params:,}")

    small = ResNet(BasicBlock, [1, 1, 1, 1], num_classes=5).to(target).eval()
    with torch.no_grad():
        print(f"small: {tuple(small(x[:1]).shape)}")


def run_clip_smoke(vision: str = "resnet", device: Optional[Any] = None) -> None:
    """작은 CLIP 모델의 인코더/유사도 logits shape 을 확인한다."""
    torch = _import_torch()
    from .common.tensor_checks import resolve_device

    target = resolve_device(device)
    model = build_tiny_clip(vision).to(target).eval()

    images = torch.randn(2, 3, SMOKE_CLIP_RESOLUTION, SMOKE_CLIP_RESOLUTION, device=target)
    texts = torch.randint(0, 128, (2, 16), device=target)

    with torch.no_grad():
        logits_per_image, logits_per_text = model(images, texts)
        image_features = model.encode_image(images)
        text_features = model.encode_text(texts)

    print(f"vision encoder : {type(model.visual).__name__}")
    print(f"image features : {tuple(image_features.shape)}")
    print(f"text features  : {tuple(text_features.shape)}")
    print(f"logits_per_image: {tuple(logits_per_image.shape)}")
    print(f"logits_per_text : {tuple(logits_per_text.shape)}")


def run_smoke(
    model: str = "all",
    vision: str = "resnet",
    *,
    seed: int = DEFAULT_SEED,
    device: str = DEFAULT_DEVICE_SPEC,
    deterministic: bool = False,
    save_path: Optional[Any] = None,
) -> Optional[Path]:
    """smoke demo 전체를 실행한다. torch 가 없으면 안내 후 ``None`` 을 반환한다.

    Returns
    -------
    Optional[Path]
        ``save_path`` 가 주어지면 저장된 checkpoint 경로, 아니면 ``None``.
        torch 가 설치되어 있지 않으면 ``None``.
    """
    try:
        _import_torch()
    except ImportError:
        _print_missing_torch()
        return None

    if model not in ("all", "resnet", "clip"):
        raise ValueError(f"model 은 'all', 'resnet', 'clip' 중 하나여야 합니다. (got {model!r})")

    validated_seed = set_seed(seed, deterministic=deterministic)
    spec = normalize_device_spec(device)
    print(f"seed={validated_seed} device={spec}")

    if model in ("all", "resnet"):
        run_resnet_smoke(spec)
    if model in ("all", "clip"):
        run_clip_smoke(vision, spec)

    if save_path is None:
        return None

    saved = save_checkpoint(
        _build_tiny_resnet(),
        save_path,
        metadata={"seed": validated_seed, "device": spec, "kind": "smoke"},
    )
    print(f"checkpoint saved: {saved}")
    return saved


# ---------------------------------------------------------------------------
# tiny train 데모
# ---------------------------------------------------------------------------
def run_tiny_training(config: RunConfig, *, resume: bool = False) -> dict[str, Any]:
    """합성 데이터로 tiny ResNet 을 학습하고 checkpoint 를 저장한다.

    실제 데이터셋 없이도 설정/시드/checkpoint 흐름을 끝까지 확인하기 위한 예제입니다.
    학습은 ``config.epochs`` 번, 매 epoch 마다 새 합성 배치 하나로 한 스텝 진행합니다.

    Returns
    -------
    dict
        ``{"history": [{"epoch": int, "loss": float}, ...], "checkpoint": Path}``
    """
    torch = _import_torch()
    from .common.tensor_checks import resolve_device

    target = resolve_device(config.device)
    set_seed(config.seed, deterministic=config.deterministic)
    print(
        f"train start: seed={config.seed} device={target} "
        f"epochs={config.epochs} batch_size={config.batch_size} lr={config.learning_rate}"
    )

    model = _build_tiny_resnet().to(target)
    optimizer = torch.optim.SGD(model.parameters(), lr=config.learning_rate)

    checkpoint_path = ensure_checkpoint_path(
        config.resolve_checkpoint_path(), name="checkpoint", must_exist=False
    )
    if resume:
        result = load_checkpoint(model, checkpoint_path, device=target)
        print(
            f"resumed from: {result.path} "
            f"(missing={len(result.missing_keys)}, unexpected={len(result.unexpected_keys)})"
        )

    generator = torch.Generator(device="cpu").manual_seed(config.seed)
    model.train()

    history: list[dict[str, Any]] = []
    for epoch in range(1, config.epochs + 1):
        images = torch.randn(
            config.batch_size, 3, TOY_IMAGE_SIZE, TOY_IMAGE_SIZE, generator=generator
        ).to(target)
        labels = torch.randint(
            0, NUM_CLASSES, (config.batch_size,), generator=generator
        ).to(target)

        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(images), labels)
        loss.backward()
        optimizer.step()

        record = {"epoch": epoch, "loss": float(loss.detach())}
        history.append(record)
        if epoch == 1 or epoch % config.log_interval == 0 or epoch == config.epochs:
            print(f"epoch {epoch}/{config.epochs} loss={record['loss']:.4f}")

    saved = save_checkpoint(
        model,
        checkpoint_path,
        metadata={
            "config": config.to_dict(),
            "history": history,
            "kind": "tiny-train",
        },
    )
    print(f"checkpoint saved: {saved}")
    return {"history": history, "checkpoint": saved}


# ---------------------------------------------------------------------------
# info
# ---------------------------------------------------------------------------
def run_info() -> int:
    """환경 정보(버전 / torch·numpy / device)를 출력한다."""
    from . import __version__

    print(f"clip_pytorch : {__version__}")
    print(f"python       : {platform.python_version()} ({platform.system()})")

    try:
        torch = _import_torch()
    except ImportError:
        print("torch        : 설치되지 않음")
        print("device       : 확인 불가 (torch 필요)")
    else:
        print(f"torch        : {torch.__version__}")
        cuda = torch.cuda.is_available()
        print(f"cuda         : {cuda} (device_count={torch.cuda.device_count() if cuda else 0})")
        from .common.tensor_checks import resolve_device

        print(f"resolved     : {resolve_device(DEFAULT_DEVICE_SPEC)}")

    try:
        import numpy
    except ImportError:
        print("numpy        : 설치되지 않음")
    else:
        print(f"numpy        : {numpy.__version__}")
    return 0


# ---------------------------------------------------------------------------
# argparse
# ---------------------------------------------------------------------------
def _add_run_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="난수 시드 (기본: 0)")
    parser.add_argument(
        "--device",
        default=DEFAULT_DEVICE_SPEC,
        help="실행 device: auto|cpu|cuda|cuda:N (기본: auto)",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="torch 결정론적 알고리즘 사용",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=f"산출물 저장 디렉터리 (기본: {DEFAULT_OUTPUT_DIR})",
    )


def build_parser() -> argparse.ArgumentParser:
    """CLI 인자 파서를 만든다."""
    parser = argparse.ArgumentParser(
        prog="clip_pytorch",
        description="clip_pytorch 실행 진입점 (info / smoke / train)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("info", help="버전과 device 환경 출력")

    smoke = subparsers.add_parser("smoke", help="ResNet/CLIP smoke demo")
    _add_run_options(smoke)
    smoke.add_argument(
        "--model",
        choices=("all", "resnet", "clip"),
        default="all",
        help="실행할 데모 (기본: all)",
    )
    smoke.add_argument(
        "--vision",
        choices=("resnet", "vit"),
        default="resnet",
        help="CLIP 데모의 vision encoder (기본: resnet)",
    )
    smoke.add_argument(
        "--save-checkpoint",
        default=None,
        help="tiny ResNet checkpoint 를 저장할 경로 (선택)",
    )

    train = subparsers.add_parser("train", help="합성 데이터로 tiny ResNet 학습")
    _add_run_options(train)
    train.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="학습 epoch 수")
    train.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="배치 크기")
    train.add_argument(
        "--learning-rate", type=float, default=DEFAULT_LEARNING_RATE, help="학습률"
    )
    train.add_argument(
        "--log-interval", type=int, default=1, help="loss 로그 주기 (epoch)"
    )
    train.add_argument(
        "--checkpoint",
        default=None,
        help=f"checkpoint 경로 (기본: <output-dir>/{DEFAULT_CHECKPOINT_FILENAME})",
    )
    train.add_argument(
        "--resume",
        action="store_true",
        help="기존 checkpoint 가 있으면 이어서 학습",
    )
    return parser


def _config_from_args(args: argparse.Namespace) -> RunConfig:
    mapping: dict[str, Any] = {
        "seed": args.seed,
        "device": args.device,
        "deterministic": args.deterministic,
        "output_dir": args.output_dir,
    }
    if args.command == "train":
        mapping.update(
            {
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "log_interval": args.log_interval,
                "checkpoint": args.checkpoint,
            }
        )
    return RunConfig.from_mapping(mapping)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI 진입점. 성공 시 0, 검증/IO 오류 시 오류 메시지를 출력하고 1 을 반환한다."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "info":
        return run_info()

    try:
        config = _config_from_args(args)
        if args.command == "smoke":
            run_smoke(
                args.model,
                args.vision,
                seed=config.seed,
                device=config.device,
                deterministic=config.deterministic,
                save_path=args.save_checkpoint,
            )
            return 0
        if args.command == "train":
            run_tiny_training(config, resume=args.resume)
            return 0
    except (ValueError, OSError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    parser.print_help()
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
