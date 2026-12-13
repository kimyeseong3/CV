# Changelog

이 저장소의 주요 변경 사항을 기록합니다.

형식은 [Keep a Changelog](https://keepachangelog.com/ko/1.1.0/) 를 따르며,
버전은 [Semantic Versioning](https://semver.org/lang/ko/) 을 기준으로 합니다.

## [Unreleased] - 2026-12-18

### Added

- `docs/usage.md`: CLI 서브커맨드(`info`/`smoke`/`train`), `RunConfig` 필드, 시드/device 설정,
  checkpoint 형식과 저장/불러오기, 입력 검증 규약, 트러블슈팅, 테스트/품질 검사 실행 방법 상세 안내
- `tests/test_packaging.py` `DocumentationTests`: README/컴포넌트 문서 존재, 필수 섹션,
  새 모듈 경로 참조, 레거시 경로 잔존 여부, 상대 마크다운 링크 유효성 검증
- `tests/test_quality_config.py`: `CHANGELOG.md` 형식/날짜/핵심 변경 기록, README·`docs/usage.md`
  품질 명령 문서화, `pyproject.toml` 의 pytest/coverage/ruff 설정 정합성 검증 (torch 불필요)

### Changed

- `README.md` 전면 개편: 최신 저장소 구조(`cli.py`, `common/*`, `scripts/`, `docs/`, `tests/unit/`),
  설치/빠른 시작, CLI 사용법, Notebook/데모 실행, ResNet/CLIP/Transformer 예제,
  공통 유틸리티, 에러 처리 표, 문서 링크 정리
- `README.md` 테스트 섹션에 `unittest`/`pytest` 실행, `compileall` 문법 검사,
  `coverage run`/`coverage report`, `ruff check`/`ruff format --check` 품질 검증 명령과
  `test_quality_config.py` 안내 추가
- `docs/usage.md` 테스트 실행 섹션에 동일한 문법/커버리지/린트/포맷 명령과
  `tests/test_quality_config.py` 항목 추가
- `pyproject.toml`: `dev` extras 에 `coverage>=7.0`, `ruff>=0.4` 추가,
  `[tool.ruff]` / `[tool.ruff.lint]`(line-length, target-version, 규칙 선택) 및
  `[tool.coverage.run]`(branch) / `[tool.coverage.report]`(show_missing, exclude_lines) 설정 추가
- `ResNet_README.md`: 실제 구현 위치(`clip_pytorch/resnet/blocks.py`, `model.py`, `factory.py`)와
  `BasicBlock`/`Bottleneck`/`build_downsample`/`ResNet._make_layer` 코드, 팩토리 예제,
  입력 검증/에러 처리, 테스트 명령으로 갱신
- `Transformer_README.md`: CLIP text encoder 기준 `clip_pytorch/transformer/` 모듈 경로,
  `LayerNorm`/`QuickGELU`/`ResidualAttentionBlock`/`Transformer` 예제, causal mask 사용법,
  입력 검증/에러 처리, 테스트 명령으로 갱신

### Fixed

- `clip_pytorch.common.io.load_checkpoint` 가 torch 미설치 환경에서도 경로 존재 여부를 먼저 확인해
  `FileNotFoundError` 를 던지던 문제 수정 (이제 torch 의존 payload 로딩 시점에 `ImportError` 가 먼저 드러남)
- `clip_pytorch.common.checkpoint.load_checkpoint_payload` 가 torch import 전에 경로 구문
  (빈 경로/NUL/디렉터리/타입)을 먼저 검증하도록 정리해, torch 미설치 환경에서도
  경로 구문 오류는 `CheckpointError`/`TypeError` 로 즉시 드러나고 파일 부재는 `ImportError` 이후로 미뤄짐
- `tests/test_common.py`, `tests/unit/test_io.py` 의 checkpoint 경로 테스트가 torch 설치 여부에 따라
  `FileNotFoundError` 또는 `ImportError` 를 기대하도록 정합성 수정

## [0.2.0] - 2026-06-04

### Added

- `src/clip_pytorch/common/` 공통 유틸리티 패키지 신설
  - `validation.py`: `ensure_positive_int`, `ensure_positive_even`, `ensure_divisible`, `ensure_stage_sizes`, `ensure_ndim` (torch 없이 동작하는 순수 파이썬 검증 헬퍼)
  - `masking.py`: `build_causal_mask` (CLIP causal attention mask 생성 로직을 공통 함수로 분리)
  - `similarity.py`: `normalize_l2` (0 벡터에서도 NaN 이 생기지 않도록 eps 클램프), `cosine_similarity_matrix`
- `src/clip_pytorch/resnet/` 하위 패키지로 분리: `blocks.py`(`BasicBlock`, `Bottleneck`, `build_downsample`), `model.py`(`ResNet`), `factory.py`(`ResNet18`~`ResNet152` 및 소문자 별칭)
- `src/clip_pytorch/transformer/` 하위 패키지로 분리: `layers.py`(`LayerNorm`, `QuickGELU`), `block.py`(`ResidualAttentionBlock`), `model.py`(`Transformer`)
- `src/clip_pytorch/clip/` 하위 패키지로 분리: `attention_pool.py`(`AttentionPool2d`), `modified_resnet.py`(`ModifiedResNet`), `vision_transformer.py`(`VisionTransformer`), `model.py`(`CLIP`)
- 생성자/`forward` 경계값 검증 강화
  - stage 크기(4개, 1 이상), 채널 수, 해상도, patch 크기 나눗셈, head 수 나눗셈, `vision_width` 하한(ResNet 2 이상 / ViT 64 이상)
  - `CLIP.encode_text`: 토큰 길이(`context_length`) 일치, 토큰 ID 범위 `[0, vocab_size)` 검증
  - `CLIP.forward`: 이미지/텍스트 차원 및 batch 크기 일치 검증
  - 각 모듈 `forward`: 입력 차원(NCHW / LND) 및 해상도 검증
- 테스트 추가
  - `tests/test_common.py`: 검증 헬퍼 단위 테스트 (torch 없이 실행 가능)
  - `tests/test_models_torch.py`: ResNet / Transformer / CLIP / vision encoder forward shape, causal mask 동작, 경계값 예외 테스트 (torch 미설치 시 자동 skip)
  - `tests/test_packaging.py`: 하위 패키지 구조 검증, 레거시 단일 모듈 제거 확인, 하위 패키지/루트 `__all__` 공개 API 검증, `pyproject.toml` 과 `__version__` 일관성 검증, 노트북의 새 모듈 경로 참조 검증

### Changed

- 루트 `clip_pytorch/__init__.py` 가 하위 패키지(`resnet`, `transformer`, `clip`)와 공통 유틸리티(`common`)의 공개 API 를 통합 re-export
- `CLIP.forward` 의 L2 정규화/코사인 유사도 계산이 `clip_pytorch.common.similarity.cosine_similarity_matrix` 를 사용하도록 변경
- `CLIP.build_attention_mask` 가 `clip_pytorch.common.build_causal_mask` 에 위임
- `CLIP.ipynb`, `ResNet.ipynb` 의 import 와 모듈 경로 설명을 새 하위 패키지 구조(`clip_pytorch.clip`, `clip_pytorch.resnet`)로 갱신하고 패키지 버전 출력 추가
- 버전 `0.1.0` -> `0.2.0` (`pyproject.toml`, `clip_pytorch.__version__`)
- `README.md` 의 저장소 구조/패키지 구성/사용법을 하위 패키지 기준으로 갱신

### Removed

- 최상위 단일 모듈 `clip.py`, `modified_resnet.py`, `resnet.py`, `transformer.py`, `vision_transformer.py` (하위 패키지로 이동)

## [0.1.0] - 2026-05-02

### Added

- `src/clip_pytorch/` 패키지 도입 (src layout)
  - `resnet.py`: `BasicBlock`, `Bottleneck`, `ResNet`, `ResNet18`~`ResNet152` 팩토리 및 소문자 별칭
  - `transformer.py`: `LayerNorm`, `QuickGELU`, `ResidualAttentionBlock`, `Transformer`
  - `modified_resnet.py`: `AttentionPool2d`, `ModifiedResNet` (CLIP vision encoder)
  - `vision_transformer.py`: `VisionTransformer` (CLIP vision encoder)
  - `clip.py`: `CLIP` 전체 모델 (`encode_image`, `encode_text`, `forward`, `build_attention_mask`)
  - `__init__.py`: 공개 API re-export 및 `__version__`
- 빌드/의존성 설정: `pyproject.toml`(setuptools src layout, optional `dev` extras), `requirements.txt`, `.gitignore`
- `notebooks/` 예제 디렉터리: `run_smoke_demo.py`(Jupyter 없이 실행하는 smoke demo)와 `README.md`
- `tests/test_packaging.py`: 패키지 구조/문법 검증, 노트북이 얇은 데모인지 검증, (torch 사용 가능 시) import 검증
- `README.md`: 저장소 구조, 설치, ResNet/CLIP/Transformer 사용법, 테스트/데모 실행 방법 정리
- `CHANGELOG.md` 신설

### Changed

- `ResNet.ipynb`, `CLIP.ipynb` 를 **얇은 데모(thin demo)** 로 축소
  - 클래스 정의를 제거하고 `src/clip_pytorch` 패키지를 import 해서 동작 확인만 수행
  - bootstrap 셀에서 `src/` 를 `sys.path` 에 추가하므로 저장소 루트/Colab 어디서든 실행 가능
- ResNet 팩토리 함수가 `num_classes` 기본값(1000)을 가지도록 변경 (기존 호출 방식은 그대로 동작)

### Fixed

- `BasicBlock` 의 첫 번째 conv 출력에 `batch_norm2` 가 적용되던 문제를 `bn1` 로 수정
- `BasicBlock` 두 번째 conv 에도 `stride` 가 적용되어 residual 덧셈 시 shape 이 맞지 않던 문제 수정
  (stride 는 첫 번째 conv 에만 적용)
- `BasicBlock.forward` 에 남아 있던 디버그용 `print(x.shape)` 출력 제거
- residual branch 마지막 BN(`bn3`)을 0 으로 초기화해 학습 초반 항등 매핑에서 시작하도록 정리

### Removed

- 노트북 안에 중복 정의되어 있던 모델 클래스들 (패키지 모듈로 이동)
