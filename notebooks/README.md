# notebooks/

노트북 대신 스크립트로 실행할 수 있는 예제 모음입니다.

## 왜 이 폴더가 있나요?

- 저장소 루트의 [`ResNet.ipynb`](../ResNet.ipynb), [`CLIP.ipynb`](../CLIP.ipynb) 는
  **얇은 데모(thin demo)** 입니다. 모델 정의는 모두 `src/clip_pytorch/` 안에 있습니다.
- 루트 노트북은 Jupyter/Colab 에서 바로 열 수 있도록 그대로 두었고,
  Jupyter 없이 같은 내용을 실행하고 싶을 때 이 폴더의 스크립트를 사용합니다.

## 실행 방법

```bash
# 저장소 루트에서
python -m pip install -r requirements.txt
python notebooks/run_smoke_demo.py                 # ResNet + CLIP 데모 모두 실행
python notebooks/run_smoke_demo.py --model resnet  # ResNet 데모만
python notebooks/run_smoke_demo.py --model clip --vision vit  # ViT 기반 CLIP 데모
```

또는 패키지를 설치한 뒤:

```bash
python -m pip install -e .
python notebooks/run_smoke_demo.py
```

## 노트북 열기

```bash
python -m pip install -e ".[dev]"
jupyter lab ResNet.ipynb CLIP.ipynb
```

Colab 에서 실행할 경우 저장소를 clone 한 뒤 노트북을 열면,
bootstrap 셀이 자동으로 `src/` 를 `sys.path` 에 추가합니다.
