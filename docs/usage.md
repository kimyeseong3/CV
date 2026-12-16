# 상세 사용 안내 (CLI · 설정 · Checkpoint · 에러 처리)

`clip_pytorch` 패키지의 실행 진입점, 설정 객체, checkpoint 형식, 에러 처리 규약,
그리고 자주 발생하는 문제 해결 방법을 정리합니다.
빠른 개요는 루트 [`README.md`](../README.md) 를 참고하세요.

## 1. 설치와 실행 경로

```bash
# 의존성 설치
python -m pip install -r requirements.txt

# 패키지 + CLI 설치
python -m pip install -e .
clip-pytorch info

# 패키지 설치 없이 실행 (src/ 를 sys.path 에 추가)
python scripts/run_experiments.py info
python scripts/run_experiments.py smoke
python notebooks/run_smoke_demo.py --model clip --vision vit
```

세 진입점(`clip-pytorch`, `python -m clip_pytorch.cli`, `scripts/run_experiments.py`)은
모두 같은 `clip_pytorch.cli:main` 을 호출하며 인자와 동작이 동일합니다.

## 2. CLI 서브커맨드

### `info`

패키지 버전, Python 버전, torch/numpy 설치 여부, CUDA 가용 여부, `auto` device 해석 결과를 출력합니다.
torch 가 없어도 종료 코드 `0` 으로 동작합니다.

```bash
python -m clip_pytorch.cli info
```

### `smoke`

작은 모델로 forward 를 실행해 shape 을 확인합니다.

```bash
python -m clip_pytorch.cli smoke                          # ResNet + CLIP 모두
python -m clip_pytorch.cli smoke --model resnet            # ResNet18/50 + custom
python -m clip_pytorch.cli smoke --model clip --vision vit # ViT 기반 CLIP
python -m clip_pytorch.cli smoke --save-checkpoint outputs/smoke.pt
```

| 옵션 | 기본값 | 설명 |
| --- | --- | --- |
| `--model` | `all` | `all`, `resnet`, `clip` 중 선택 |
| `--vision` | `resnet` | CLIP vision encoder: `resnet` 또는 `vit` |
| `--seed` | `0` | 난수 시드 (`0 <= seed <= 2**32 - 1`) |
| `--device` | `auto` | `auto`, `cpu`, `cuda`, `cuda:N`, `mps`, `mps:N` |
| `--deterministic` | off | torch 결정론적 알고리즘 사용 |
| `--output-dir` | `outputs` | 산출물 디렉터리 |
| `--save-checkpoint` | 없음 | tiny ResNet checkpoint 저장 경로 (선택) |

- ResNet smoke 는 `(2, 3, 224, 224)` 입력으로 `ResNet18`, `ResNet50`, 커스텀 4-stage ResNet 을 확인합니다.
- CLIP smoke 는 내부적으로 아주 작은 CLIP 모델(`image_resolution=32`, `context_length=16`,
  `vocab_size=128`)을 만들어 `encode_image`, `encode_text`, `forward` shape 을 출력합니다.
- torch 가 설치되어 있지 않으면 안내 메시지를 출력하고 데모를 건너뜁니다 (종료 코드 `0`).

### `train`

실제 데이터셋 없이 합성 데이터(32x32, 10 클래스)로 tiny ResNet
(`BasicBlock`, layers `[1, 1, 1, 1]`)을 학습하고 checkpoint 를 저장합니다.

```bash
python -m clip_pytorch.cli train --epochs 2 --batch-size 4 --device cpu \
    --output-dir outputs/tiny

# 저장된 checkpoint 로 이어서 학습
python -m clip_pytorch.cli train --epochs 2 --device cpu \
    --checkpoint outputs/tiny/model.pt --resume
```

| 옵션 | 기본값 | 설명 |
| --- | --- | --- |
| `--epochs` | `1` | 학습 epoch 수 (>= 1) |
| `--batch-size` | `4` | 배치 크기 (>= 1) |
| `--learning-rate` | `1e-3` | SGD 학습률 (> 0, 유한 실수) |
| `--log-interval` | `1` | loss 로그 주기 (epoch) |
| `--checkpoint` | `<output-dir>/model.pt` | checkpoint 저장/불러오기 경로 |
| `--resume` | off | 기존 checkpoint 를 불러와 이어서 학습 |
| `--output-dir` | `outputs` | 기본 checkpoint 디렉터리 |
| `--seed` / `--device` / `--deterministic` | `0` / `auto` / off | 공통 실행 옵션 |

학습은 epoch 마다 새 합성 배치 하나로 한 스텝 진행하며,
checkpoint metadata 에 `config`, `history`, `kind="tiny-train"` 를 함께 저장합니다.
`--resume` 인데 checkpoint 파일이 없으면 `FileNotFoundError` 가 CLI 에서
`error:` 메시지로 출력되고 종료 코드 `1` 을 반환합니다.

## 3. RunConfig

노트북/스크립트/CLI 가 공유하는 설정 객체입니다. 생성 시점에 모든 필드를 검증합니다.

```python
from clip_pytorch.common import RunConfig

config = RunConfig(seed=7, device="cpu", epochs=2, batch_size=8)
config.replace(epochs=3)                  # 일부 필드만 바꾼 새 설정
RunConfig.from_mapping({"seed": 1, "device": "auto"})
config.to_dict()                          # JSON/checkpoint metadata 용 dict
config.resolve_checkpoint_path()          # checkpoint 또는 output_dir/model.pt
```

| 필드 | 기본값 | 검증 규칙 |
| --- | --- | --- |
| `seed` | `0` | 정수, `0 <= seed <= 2**32 - 1` |
| `device` | `"auto"` | `auto`, `cpu`, `cuda`, `cuda:N`, `mps`, `mps:N` (소문자 정규화) |
| `deterministic` | `False` | `bool` 만 허용 |
| `output_dir` | `Path("outputs")` | 비어 있지 않은 str / `PathLike` |
| `checkpoint` | `None` | `None` 또는 비어 있지 않은 경로 |
| `epochs` | `1` | 정수 >= 1 |
| `batch_size` | `4` | 정수 >= 1 |
| `learning_rate` | `1e-3` | 유한 실수 > 0 |
| `log_interval` | `10` | 정수 >= 1 (CLI `--log-interval` 기본값은 `1`) |
| `num_workers` | `0` | 정수 >= 0 |

- `device` 문자열 정규화(`normalize_device_spec`)는 torch 없이 동작하지만,
  실제 사용 가능 여부 확인(`resolve_device`)은 torch 가 필요합니다.
- `RunConfig.replace()` / `from_mapping()` 에 알 수 없는 필드가 있으면 `ConfigError` 를 던집니다.

## 4. 재현성: 시드와 device

```python
from clip_pytorch.common import seed_worker, resolve_device, set_seed

validated = set_seed(7, deterministic=True)   # random / numpy / torch(+cuda) 시드 설정
device = resolve_device("auto")               # CUDA 가능 시 cuda, 아니면 cpu
```

- `set_seed` 는 `0 <= seed <= 2**32 - 1` 범위를 검증하고 검증된 시드를 반환합니다.
- `torch`/`numpy` 가 없어도 `random` 시드만 설정하고 정상 동작합니다.
- `DataLoader(worker_init_fn=seed_worker)` 로 워커별 시드를 다르게 줄 수 있습니다.
- `resolve_device` 는 사용할 수 없는 `cuda`/`mps` 나 범위를 벗어난 device index 에 대해 `ConfigError` 를 던집니다.

## 5. Checkpoint 저장과 불러오기

저장 형식:

```python
{
    "state_dict": {"conv1.weight": Tensor, ...},
    "metadata": {"seed": 7, "kind": "smoke"}   # 선택
}
```

### 저장

```python
from clip_pytorch.common import save_checkpoint

# nn.Module 또는 state_dict(dict[str, Tensor]) 모두 허용
saved_path = save_checkpoint(model, "outputs/tiny/model.pt", metadata={"seed": 7})
```

- 상위 디렉터리가 없으면 자동으로 만듭니다.
- `state_dict` 는 비어 있지 않은 `dict[str, Tensor]` 여야 합니다.

### 불러오기

```python
from clip_pytorch.common import load_checkpoint, load_state_dict, load_checkpoint_payload

# 1) 모듈에 적재하고 결과 요약 받기
result = load_checkpoint(model, "outputs/tiny/model.pt", device="cpu", strict=True)
print(result.path, result.metadata)
print(result.missing_keys, result.unexpected_keys, result.is_exact_match)

# 2) state_dict 만 필요할 때
state = load_state_dict("outputs/tiny/model.pt", map_location="cpu")

# 3) payload 전체 (state_dict, metadata) 가 필요할 때
state, metadata = load_checkpoint_payload("outputs/tiny/model.pt")
```

- `{"state_dict": ..., "metadata": ...}` 형태와 state_dict 를 그대로 저장한 형태를 모두 읽을 수 있습니다.
- `load_checkpoint(..., device="auto")` 는 `resolve_device("auto")` 로 실제 device 를 정한 뒤 `map_location` 으로 사용합니다.
- `strict=True` 인데 키가 맞지 않으면 `module.load_state_dict` 가 던지는 예외(`RuntimeError`)가 전달됩니다.

## 6. 입력/설정 검증 규약

모델 생성자와 `forward` / `encode_*` 는 잘못된 입력을 내부 연산 전에 검증합니다.

| 대상 | 검증 내용 | 예외 |
| --- | --- | --- |
| ResNet 생성자 | `layers` 정확히 4개 & 각 값 >= 1, `num_classes`/`num_channels` >= 1, `block` 이 클래스 | `ConfigError` / `TypeError` |
| ResNet `forward` | 4차원 실수 텐서, 채널 수 == `num_channels` | `TypeError` / `InputError` |
| Transformer 생성자 | `width`/`layers`/`heads` >= 1, `width % heads == 0`, `attn_mask` 가 `(seq, seq)` | `ConfigError` / `TypeError` |
| Transformer `forward` | 3차원 실수 텐서, 마지막 차원 == `width` | `TypeError` / `InputError` |
| CLIP 생성자 | stage 구성 4개, vision_width 하한(ResNet 2 이상 / ViT 64 이상), ViT 는 `vision_patch_size` 필수 | `ConfigError` / `TypeError` |
| CLIP `encode_text` | 2차원 정수 토큰 텐서, 길이 == `context_length`, 토큰 ID `[0, vocab_size)` | `TypeError` / `InputError` |
| CLIP `forward` | 이미지/텍스트 batch 크기 일치, 두 텐서 device 일치 | `InputError` |
| `normalize_l2` / `cosine_similarity_matrix` | 실수 2차원 텐서, 임베딩 차원 일치, 빈 batch 불가 | `TypeError` / `InputError` |

예외 계층:

```
ValueError
├── ConfigError      # 설정 파라미터 오류
├── InputError       # 입력 텐서 오류
└── CheckpointError  # checkpoint 경로/payload 오류
TypeError              # 타입 자체가 다름
FileNotFoundError      # 없는 checkpoint 파일
ImportError            # torch 미설치
```

`ConfigError` / `InputError` / `CheckpointError` 는 모두 `ValueError` 하위 타입이므로
`except ValueError` 로 한 번에 잡을 수도 있습니다.

## 7. 트러블슈팅

### `torch` 가 설치되어 있지 않습니다

- 증상: 모델 import, `smoke`/`train`, checkpoint 저장/불러오기에서 `ImportError` 또는 안내 메시지.
- 해결: `python -m pip install -r requirements.txt` (또는 `pip install -e .`).
- 참고: `python -m clip_pytorch.cli info`, `tests/test_common.py`, `tests/test_packaging.py`,
  `tests/unit/*` 는 torch 없이도 실행됩니다.

### `ConfigError: ... device ... 사용할 수 없습니다`

- 증상: `--device cuda` 또는 `cuda:1` 지정 시 CUDA 미가용/index 초과.
- 해결: `--device auto` 또는 `--device cpu` 사용, CUDA 환경이면 `torch.cuda.device_count()` 확인.

### `ConfigError: layers 는 4개 stage 크기를 가져야 합니다`

- 원인: `ResNet(..., layers=...)` 또는 CLIP 의 `vision_layers` tuple 길이가 4가 아님.
- 해결: `[3, 4, 6, 3]` 처럼 4개 stage 크기를 전달. ViT 를 원하면 CLIP 에 정수 `vision_layers` 를 전달.

### `InputError: text 의 토큰 길이는 context_length(...) 와 같아야 합니다`

- 원인: 텍스트 텐서의 두 번째 차원이 `context_length` 와 다름.
- 해결: 입력 토큰을 `context_length` 길이로 padding/truncate.
  토큰은 정수 dtype 이어야 하며 값은 `[0, vocab_size)` 범위여야 합니다.

### `TypeError: ... 는 실수 dtype 텐서여야 합니다`

- 원인: 이미지 텐서가 정수/bool 등 실수가 아닌 dtype.
- 해결: `images.float()` 등으로 실수 텐서로 변환.

### `FileNotFoundError` / `CheckpointError`

- `--resume` 또는 `load_checkpoint` 에서 파일이 없으면 `FileNotFoundError`.
- 경로가 비었거나 디렉터리이거나 payload 구조가 잘못되면 `CheckpointError`.
- 해결: 경로 확인 후 `save_checkpoint` 로 먼저 저장하거나 `--resume` 을 제거.

### CLI 가 `error: ...` 를 출력하고 종료 코드 1

- 원인: 검증(`ValueError`), IO(`OSError`), torch 미설치(`ImportError`) 등.
- 해결: 메시지에 표시된 인자/경로를 수정. 도움말은 `python -m clip_pytorch.cli --help`,
  서브커맨드별로 `... smoke --help`, `... train --help`.

## 8. 테스트 실행

```bash
# 전체 (torch 없으면 torch 의존 테스트 자동 skip)
python -m unittest discover -s tests -v

# torch 불필요 테스트만
python -m unittest discover -s tests/unit -v
python -m unittest discover -s tests -p "test_packaging.py" -v
python -m unittest discover -s tests -p "test_quality_config.py" -v

# pytest 사용 시
pytest -q
pytest tests/unit -q

# 문법 검사 (외부 도구 불필요)
python -m compileall -q src scripts notebooks tests

# 커버리지 / 린트 / 포맷 확인 (dev extras 설치 시, 설정은 pyproject.toml)
python -m coverage run -m unittest discover -s tests && python -m coverage report -m
python -m ruff check .
python -m ruff format --check .
```

| 테스트 파일 | 내용 | torch 필요 |
| --- | --- | --- |
| `tests/test_packaging.py` | 패키지 구조, 공개 API, 버전, 노트북/문서 정합성 | 아니오 |
| `tests/test_common.py` | 검증/설정/시드/checkpoint/IO/텐서 검증 단위 테스트 | 아니오 |
| `tests/test_quality_config.py` | CHANGELOG 형식, README 품질 명령, pyproject 도구 설정 | 아니오 |
| `tests/unit/test_validation.py` | 검증 헬퍼 경계값 | 아니오 |
| `tests/unit/test_io.py` | checkpoint 경로/저장/불러오기/결과 요약 | 일부만 |
| `tests/test_checks_torch.py` | 텐서 검증/checkpoint IO 실동작 | 예 |
| `tests/test_models_torch.py` | ResNet/Transformer/CLIP forward 및 경계값 | 예 |

## 9. 관련 문서

- [`../ResNet_README.md`](../ResNet_README.md) — ResNet 블록/단계 구조와 구현 사용법
- [`../Transformer_README.md`](../Transformer_README.md) — Transformer/CLIP text encoder 구조와 사용법
- [`../notebooks/README.md`](../notebooks/README.md) — 노트북/데모 스크립트 실행
- [`../CHANGELOG.md`](../CHANGELOG.md) — 버전별 변경 이력
