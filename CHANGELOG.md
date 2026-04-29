# Changelog

이 저장소의 주요 변경 사항을 기록합니다.

형식은 [Keep a Changelog](https://keepachangelog.com/ko/1.1.0/) 를 따르며,
버전은 [Semantic Versioning](https://semver.org/lang/ko/) 을 기준으로 합니다.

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
