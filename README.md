# cv — CLIP / ResNet / Transformer 직접 구현

논문을 읽고 PyTorch 로 직접 구현하면서 정리한 저장소입니다.
노트북(`ResNet.ipynb`, `CLIP.ipynb`)은 **얇은 데모(thin demo)** 로만 사용하고,
실제 모델/유틸리티 코드는 `src/clip_pytorch/` 패키지에 모여 있습니다.

- CLIP 논문: <https://arxiv.org/abs/2103.00020>
- ResNet 논문: <https://arxiv.org/abs/1512.03385>
- Transformer 논문: <https://arxiv.org/abs/1706.03762>

## 목차

- [저장소 구조](#저장소-구조)
- [패키지 구성](#패키지-구성)
- [설치](#설치)
- [빠른 시작](#빠른-시작)
- [CLI 사용법](#cli-사용법)
- [Notebook / 데모 실행](#notebook--데모-실행)
- [모델 사용법](#모델-사용법)
- [공통 유틸리티](#공통-유틸리티)
- [에러 처리](#에러-처리)
- [테스트](#테스트)
- [문서](#문서)

## 저장소 구조

```
.
├── README.md                  # 이 문서 (전체 개요 / 빠른 시작)
├── CHANGELOG.md               # 변경 이력
├── ResNet.ipynb               # 얇은 데모: ResNet18/50 실행 예제
├── CLIP.ipynb                 # 얇은 데모: 작은 CLIP forward 예제
├── ResNet_README.md           # ResNet 구현 해설과 사용 예제
├── Transformer_README.md      # Transformer 구현 해설과 사용 예제
├── docs/
│   └── usage.md               # CLI / 설정 / checkpoint / 트러블슈팅 상세 안내
├── notebooks/
│   ├── README.md              # 노트북/데모 실행 안내
│   └── run_smoke_demo.py      # Jupyter 없이 실행하는 smoke demo (CLI 래퍼)
├── scripts/
│   └── run_experiments.py     # 설치 없이 src/ 를 sys.path 에 추가해 CLI 실행
├── src/
│   └── clip_pytorch/
│       ├── __init__.py                # 공개 API 통합 re-export + __version__
│       ├── cli.py                     # info / smoke / train CLI 진입점
│       ├── common/                    # 공통 유틸리티 (torch 없이도 일부 사용 가능)
│       │   ├── __init__.py
│       │   ├── errors.py              # ConfigError, InputError, CheckpointError
│       │   ├── validation.py          # ensure_positive_int, ensure_divisible, ...
│       │   ├── config.py              # RunConfig, ensure_seed, normalize_device_spec
│       │   ├── seed.py                # set_seed, seed_worker
│       │   ├── checkpoint.py          # state_dict 저장/불러오기, 경로 검증
│       │   ├── io.py                  # save_checkpoint / load_checkpoint 통합 진입점
│       │   ├── tensor_checks.py       # 텐서 dtype/차원/device 검증, resolve_device
│       │   ├── masking.py             # build_causal_mask
│       │   └── similarity.py          # normalize_l2, cosine_similarity_matrix
│       ├── resnet/                    # ResNet 계열
│       │   ├── __init__.py
│       │   ├── blocks.py              # BasicBlock, Bottleneck, build_downsample
│       │   ├── model.py               # ResNet
│       │   └── factory.py             # ResNet18~ResNet152 (+ 소문자 별칭)
│       ├── transformer/               # CLIP text encoder
│       │   ├── __init__.py
│       │   ├── layers.py              # LayerNorm, QuickGELU
│       │   ├── block.py               # ResidualAttentionBlock
│       │   └── model.py               # Transformer
│       └── clip/                      # CLIP 전체 모델 + vision encoder
│           ├── __init__.py
│           ├── attention_pool.py      # AttentionPool2d
│           ├── modified_resnet.py     # ModifiedResNet
│           ├── vision_transformer.py  # VisionTransformer
│           └── model.py               # CLIP
├── tests/
│   ├── _support.py                    # 테스트 공용 헬퍼
│   ├── test_packaging.py              # 구조/노트북/버전/문서 정합성 (torch 불필요)
│   ├── test_common.py                 # 공통 모듈 단위 테스트 (torch 불필요)
│   ├── test_checks_torch.py           # 텐서 검증 / checkpoint 동작 (torch 필요)
│   ├── test_models_torch.py           # 모델 forward / 경계값 (torch 필요)
│   └── unit/
│       ├── test_validation.py         # 검증 헬퍼 경계값 테스트
│       └── test_io.py                 # checkpoint IO 테스트
├── pyproject.toml             # 패키지/빌드 설정 (src layout)
└── requirements.txt           # 의존성 목록
```

## 패키지 구성

모델 코드는 용도별 하위 패키지로 나뉘어 있고, 루트 `clip_pytorch` 에서 모든 공개 API 를 한 번에 import 할 수 있습니다.

| 모듈 | 주요 심볼 |
| --- | --- |
| `clip_pytorch.resnet` | `BasicBlock`, `Bottleneck`, `ResNet`, `ResNet18`~`ResNet152`, `resnet18`~`resnet152`, `Block` |
| `clip_pytorch.transformer` | `LayerNorm`, `QuickGELU`, `ResidualAttentionBlock`, `Transformer` |
| `clip_pytorch.clip` | `CLIP`, `ModifiedResNet`, `AttentionPool2d`, `VisionTransformer` |
| `clip_pytorch.common` | `RunConfig`, `set_seed`, `save_checkpoint`, `load_checkpoint`, `build_causal_mask`, `normalize_l2`, `cosine_similarity_matrix`, 검증 헬퍼, 예외 타입 |

```python
import clip_pytorch
from clip_pytorch import CLIP, ResNet50                    # 통합 export
from clip_pytorch.resnet import BasicBlock, Bottleneck     # 하위 패키지 직접 import
from clip_pytorch.common import RunConfig, build_causal_mask
```

## 설치

```bash
# 1) 의존성만 설치
python -m pip install -r requirements.txt

# 2) 패키지로 설치 (권장: CLI `clip-pytorch` 명령도 함께 설치됨)
python -m pip install -e .

# 3) 테스트/노트북 도구까지 함께
python -m pip install -e ".[dev]"
```

요구 사항: Python 3.9+, `torch>=1.13`, `numpy>=1.23`.
패키지를 설치하지 않아도 `scripts/run_experiments.py` / `notebooks/run_smoke_demo.py` 는
`src/` 를 `sys.path` 에 추가해 바로 실행됩니다.

## 빠른 시작

```python
import torch
from clip_pytorch import CLIP, ResNet50, Transformer

# 1) ResNet: (batch, 3, H, W) -> (batch, num_classes)
resnet = ResNet50(num_classes=10)
print(resnet(torch.randn(2, 3, 224, 224)).shape)     # torch.Size([2, 10])

# 2) Transformer: (sequence, batch, width) -> (sequence, batch, width)
transformer = Transformer(width=64, layers=2, heads=4)
print(transformer(torch.randn(8, 2, 64)).shape)      # torch.Size([8, 2, 64])

# 3) CLIP: (batch, 3, H, W) + (batch, context_length) -> (batch, batch) 유사도 2종
model = CLIP(
    embed_dim=32,
    image_resolution=32,
    vision_layers=(1, 1, 1, 1),   # tuple -> ModifiedResNet
    vision_width=4,
    vision_patch_size=None,
    context_length=16,
    vocab_size=128,
    transformer_width=32,
    transformer_heads=2,
    transformer_layers=1,
)
images = torch.randn(2, 3, 32, 32)
texts = torch.randint(0, 128, (2, 16))
logits_per_image, logits_per_text = model(images, texts)
print(logits_per_image.shape, logits_per_text.shape)  # torch.Size([2, 2]) torch.Size([2, 2])
```

환경 확인:

```bash
python -m clip_pytorch.cli info        # 패키지 버전 / torch / device 확인
python scripts/run_experiments.py smoke  # ResNet + CLIP smoke demo
```

## CLI 사용법

설치 후에는 `clip-pytorch`, 설치 전에는 `python -m clip_pytorch.cli` 또는
`python scripts/run_experiments.py` 로 동일한 명령을 실행할 수 있습니다.

```bash
# 환경 정보
python -m clip_pytorch.cli info

# smoke demo (ResNet + CLIP)
python -m clip_pytorch.cli smoke
python -m clip_pytorch.cli smoke --model resnet
python -m clip_pytorch.cli smoke --model clip --vision vit --seed 7 --device cpu

# 합성 데이터로 tiny ResNet 학습 + checkpoint 저장
python -m clip_pytorch.cli train --epochs 2 --batch-size 4 --output-dir outputs/tiny
python -m clip_pytorch.cli train --epochs 2 --device cpu --checkpoint outputs/tiny/model.pt --resume
```

주요 옵션: `--seed`, `--device {auto,cpu,cuda,cuda:N,mps}`, `--deterministic`, `--output-dir`,
`--model {all,resnet,clip}`, `--vision {resnet,vit}`, `--save-checkpoint`,
`--epochs`, `--batch-size`, `--learning-rate`, `--log-interval`, `--checkpoint`, `--resume`.
자세한 내용은 [`docs/usage.md`](docs/usage.md) 를 참고하세요.

## Notebook / 데모 실행

```bash
# Jupyter 로 얇은 데모 노트북 열기
jupyter lab ResNet.ipynb CLIP.ipynb

# 노트북 없이 같은 데모 실행
python notebooks/run_smoke_demo.py
python notebooks/run_smoke_demo.py --model resnet
python notebooks/run_smoke_demo.py --model clip --vision vit --seed 7
```

- 노트북의 bootstrap 셀이 `src/` 를 `sys.path` 에 추가하므로 저장소 루트/Colab 어디서든 실행됩니다.
- 모델 클래스 정의는 노트북에 없고 모두 `clip_pytorch` 패키지를 import 합니다.
- `notebooks/run_smoke_demo.py` 는 `--model`, `--vision`, `--seed`, `--device`,
  `--save-checkpoint` 옵션을 받아 `clip_pytorch.cli` 로 전달합니다.
- 상세 안내는 [`notebooks/README.md`](notebooks/README.md).

## 모델 사용법

### ResNet

```python
import torch
from clip_pytorch import ResNet18, ResNet50
from clip_pytorch.resnet import BasicBlock, Bottleneck, ResNet

x = torch.randn(2, 3, 224, 224)

model = ResNet50(num_classes=10)
print(model(x).shape)                        # torch.Size([2, 10])

# 커스텀 구조 (4개 stage 크기 지정, 각 값 >= 1)
small = ResNet(BasicBlock, [1, 1, 1, 1], num_classes=5)
deep = ResNet(Bottleneck, [3, 4, 6, 3], num_classes=1000, zero_init_residual=True)
```

제공되는 팩토리: `ResNet18`, `ResNet34`, `ResNet50`, `ResNet101`, `ResNet152`
(소문자 별칭 `resnet18` ~ `resnet152` 포함).
구조 해설과 예제는 [`ResNet_README.md`](ResNet_README.md).

### CLIP

```python
import torch
from clip_pytorch import CLIP

# tuple/list -> ModifiedResNet vision encoder
model = CLIP(
    embed_dim=512,
    image_resolution=224,
    vision_layers=(3, 4, 6, 3),   # ResNet-50 계열 stage 구성
    vision_width=64,
    vision_patch_size=None,
    context_length=77,
    vocab_size=49408,
    transformer_width=512,
    transformer_heads=8,
    transformer_layers=12,
)

images = torch.randn(2, 3, 224, 224)
texts = torch.randint(0, 49408, (2, 77))

logits_per_image, logits_per_text = model(images, texts)  # (2, 2), (2, 2)
image_features = model.encode_image(images)               # (2, 512)
text_features = model.encode_text(texts)                  # (2, 512)
```

`vision_layers` 에 정수(`int`)를 넘기면 `VisionTransformer` 가 선택됩니다.

```python
vit_clip = CLIP(
    embed_dim=512,
    image_resolution=224,
    vision_layers=12,        # int -> VisionTransformer
    vision_width=768,
    vision_patch_size=32,
    context_length=77,
    vocab_size=49408,
    transformer_width=512,
    transformer_heads=8,
    transformer_layers=12,
)
```

입력 경계값(해상도, 토큰 길이, 토큰 ID 범위, batch 크기/device 일치 등)은
생성자와 `forward` / `encode_*` 에서 검증됩니다.

### Transformer

```python
import torch
from clip_pytorch import Transformer
from clip_pytorch.common import build_causal_mask

transformer = Transformer(width=512, layers=12, heads=8)
x = torch.randn(77, 2, 512)      # (sequence, batch, width)
print(transformer(x).shape)      # torch.Size([77, 2, 512])

# causal mask 를 직접 만들어 causal Transformer 로 사용
causal = Transformer(width=512, layers=12, heads=8, attn_mask=build_causal_mask(77))
```

`CLIP.build_attention_mask()` 도 내부적으로 `clip_pytorch.common.build_causal_mask` 를 사용합니다.
개념 정리는 [`Transformer_README.md`](Transformer_README.md).

## 공통 유틸리티

```python
import torch
from clip_pytorch.common import (
    RunConfig,
    build_causal_mask,
    cosine_similarity_matrix,
    normalize_l2,
    set_seed,
    save_checkpoint,
    load_checkpoint,
    ensure_positive_int,
)

# 1) 검증 헬퍼 (torch 불필요)
width = ensure_positive_int("width", 64)       # 타입 오류 -> TypeError, 범위 오류 -> ConfigError

# 2) 실행 설정 + 재현 가능한 시드
config = RunConfig(seed=7, device="cpu", epochs=2, batch_size=8, output_dir="outputs/tiny")
set_seed(config.seed, deterministic=config.deterministic)

# 3) 마스킹 / 유사도
mask = build_causal_mask(4)                              # (4, 4), 상삼각 -inf
feats = normalize_l2(torch.tensor([[3.0, 4.0]]))         # 0 벡터도 NaN 없음
sim = cosine_similarity_matrix(feats, feats)             # (1, 1) 코사인 유사도

# 4) checkpoint 저장 / 불러오기
from clip_pytorch import ResNet18
model = ResNet18(num_classes=10)
path = save_checkpoint(model, "outputs/tiny/model.pt", metadata={"epoch": 1, "seed": 7})
result = load_checkpoint(model, path, device="cpu")
print(result.path, result.metadata, result.is_exact_match)
```

- `RunConfig` 는 생성 시점에 모든 필드를 검증하고 `to_dict()` / `replace()` / `from_mapping()` 을 제공합니다.
- checkpoint 는 `{"state_dict": ..., "metadata": ...}` 형태로 저장되며, metadata 없는 raw state_dict 도 불러올 수 있습니다.
- `torch` 가 없는 환경에서도 `validation`, `errors`, `config`, 경로 검증 등은 import/실행할 수 있습니다.

## 에러 처리

커스텀 예외 `ConfigError`, `InputError`, `CheckpointError` 는 모두 `ValueError` 의 하위 타입입니다.
따라서 기존처럼 `except ValueError` 만 잡아도 동작하고, 필요하면 구체 타입으로 원인을 구분할 수 있습니다.

| 예외 | 발생 상황 | 예시 |
| --- | --- | --- |
| `TypeError` | 인자 타입이 규약과 다름 | `ensure_positive_int("n", "3")`, 실수 대신 정수 텐서, 토큰에 float 텐서 |
| `ConfigError` | 설정 파라미터가 허용 범위 밖 | `layers` 가 4개가 아님, `width` 가 `heads` 로 나누어 떨어지지 않음, 사용할 수 없는 `cuda`/`mps` |
| `InputError` | 입력 텐서의 차원/크기/device/내용 오류 | 채널 수 불일치, `context_length` 불일치, 토큰 ID가 `[0, vocab_size)` 밖, batch 크기 또는 device 불일치 |
| `CheckpointError` | checkpoint 경로/payload 구조 오류 | 빈 경로, 디렉터리 경로, 손상되었거나 `dict[str, Tensor]` 가 아닌 payload |
| `FileNotFoundError` | 불러올 checkpoint 파일이 없음 | `load_checkpoint(model, "missing.pt")` |
| `ImportError` | `torch` 가 필요한 기능인데 미설치 | `smoke`/`train` 실행, checkpoint 저장/불러오기 |
| `OSError` | 파일 시스템 오류 | 저장 권한 없음, 디스크 오류 등 |

CLI 는 검증/IO 오류(`ValueError`, `OSError`, `ImportError`)를 잡아
`error: <메시지>` 를 표준 에러(stderr)로 출력하고 종료 코드 `1` 을 반환합니다.
`info` 는 torch 가 없어도 환경 요약을 출력하고 `0` 을 반환합니다.
`smoke` 는 torch 가 없으면 안내 메시지를 출력하고 데모를 건너뜁니다.

자주 겪는 문제와 해결 방법은 [`docs/usage.md`](docs/usage.md#트러블슈팅) 에 정리했습니다.

## 테스트

```bash
# 전체 테스트 (표준 라이브러리만으로 실행 가능; torch 미설치 환경에서는 torch 테스트 자동 skip)
python -m unittest discover -s tests -v

# 특정 디렉터리/모듈만
python -m unittest discover -s tests/unit -v
python -m unittest discover -s tests -p "test_packaging.py" -v

# pytest 가 설치되어 있으면 (pyproject.toml 에 pythonpath=src 설정됨)
pytest
pytest tests/unit -q

# 문법 검사 (torch / 외부 도구 불필요)
python -m compileall -q src scripts notebooks tests

# 커버리지 측정 (dev extras 설치 시)
python -m coverage run -m unittest discover -s tests
python -m coverage report -m

# 린트 / 포맷 확인 (dev extras 설치 시, 설정은 pyproject.toml)
python -m ruff check .
python -m ruff format --check .
```

한 번에 품질 검사까지 돌리려면:

```bash
python -m pip install -e ".[dev]"
python -m compileall -q src scripts notebooks tests \
  && python -m unittest discover -s tests \
  && python -m ruff check . \
  && python -m ruff format --check .
```

- torch 없이 실행되는 테스트: `test_packaging.py`, `test_common.py`, `test_quality_config.py`, `tests/unit/*`
- torch 가 필요해 자동 skip 되는 테스트: `test_checks_torch.py`, `test_models_torch.py`
- `test_packaging.py` 는 패키지 구조, 공개 API, 버전/노트북/문서 정합성을 검증합니다.
- `test_quality_config.py` 는 `CHANGELOG.md` 형식, README 품질 명령, `pyproject.toml` 도구 설정을 검증합니다.
- 커버리지/린트/포맷 도구 설정은 모두 `pyproject.toml` 의 `[tool.coverage.*]` / `[tool.ruff]` 에 모여 있습니다.

## 문서

- [`docs/usage.md`](docs/usage.md) — CLI / 설정 / checkpoint / 에러 처리 / 트러블슈팅 상세 안내
- [`ResNet_README.md`](ResNet_README.md) — ResNet 블록/단계 구조와 구현 사용법
- [`Transformer_README.md`](Transformer_README.md) — Transformer/CLIP text encoder 구조와 사용법
- [`notebooks/README.md`](notebooks/README.md) — 노트북/스크립트 데모 실행 방법
- [`CHANGELOG.md`](CHANGELOG.md) — 변경 이력
