# ResNet PyTorch 구현 분석

ResNet 논문("Deep Residual Learning for Image Recognition")을 읽고 PyTorch 로 직접 구현하면서
정리한 내용입니다. 특히 Bottleneck 구조와 shortcut connection, 그리고 `_make_layer` 의
stage 구성 방식을 코드 기준으로 설명합니다.

- 논문: <https://arxiv.org/abs/1512.03385>
- 구현 코드:
  - `src/clip_pytorch/resnet/blocks.py` — `BasicBlock`, `Bottleneck`, `build_downsample`
  - `src/clip_pytorch/resnet/model.py` — `ResNet`, `_make_layer`
  - `src/clip_pytorch/resnet/factory.py` — `ResNet18` ~ `ResNet152` (+ 소문자 별칭)

## 기본 구조

ResNet 은 크게 4개의 stage(`layer1`~`layer4`)로 나뉘고, 각 stage 는 여러 residual block 으로 구성됩니다.

```
Conv1 (7x7, stride 2) → BN → ReLU → MaxPool (3x3, stride 2)
  → [Stage 1: layer1] → [Stage 2: layer2] → [Stage 3: layer3] → [Stage 4: layer4]
  → AdaptiveAvgPool → FC
```

- `conv1`: 입력 채널(`num_channels`, 기본 3) → 64, `kernel_size=7`, `stride=2`, `padding=3`
- `maxpool`: `kernel_size=3`, `stride=2`, `padding=1`
- 각 stage 의 첫 블록에서만 downsampling(stride=2) 또는 채널 확장이 일어납니다.
- 마지막 `fc` 입력 차원은 `512 * block.expansion` 입니다.

## Residual Block 의 두 가지 타입

### 1. `BasicBlock` (ResNet-18, 34)

`src/clip_pytorch/resnet/blocks.py` 에 정의되어 있습니다. `expansion = 1` 이라 채널 수가 변하지 않습니다.

```python
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None, norm_layer=None):
        super().__init__()
        # 첫 번째 conv 에만 stride 적용, 두 번째 conv 는 항상 stride=1
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = norm_layer(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1, bias=False)
        self.bn2 = norm_layer(out_channels)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(identity)
        return self.relu(out + identity)
```

두 개의 3x3 conv 로 구성된 간단한 구조입니다.

### 2. `Bottleneck` (ResNet-50, 101, 152)

`expansion = 4` 로 출력 채널이 중간 채널의 4배가 됩니다.

```python
class Bottleneck(nn.Module):
    expansion = 4

    def forward(self, x):
        identity = x
        # 1x1 conv: 채널 축소
        out = self.relu(self.bn1(self.conv1(x)))
        # 3x3 conv: feature 추출 (여기에만 stride 적용)
        out = self.relu(self.bn2(self.conv2(out)))
        # 1x1 conv: 채널 확장 (planes -> planes * 4)
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(identity)
        return self.relu(out + identity)
```

**왜 Bottleneck 을 쓸까?**

- 3x3 conv 를 2개 쌓는 대신 1x1 → 3x3 → 1x1 로 구성합니다.
- 중간 채널을 줄여서(전형적으로 `planes`) 연산량을 크게 줄입니다.
- 깊은 네트워크(ResNet-50/101/152)에서 효율적입니다.

`Bottleneck` 생성자는 `groups`, `base_width`, `dilation`, `zero_init_residual` 도 지원합니다.
`zero_init_residual=True` 이면 마지막 BN(`bn3`)의 weight/bias 를 0 으로 초기화해
학습 초반 residual branch 가 항등 매핑에서 시작하도록 합니다.
CLIP 쪽 초기화 코드가 `name.endswith("bn3.weight")` 를 검사하므로 마지막 BN 이름은 `bn3` 로 유지됩니다.

## 핵심: Shortcut Connection 과 차원 맞추기

ResNet 의 핵심은 `y = F(x) + x` 입니다.

```python
out = out + identity   # residual connection
return self.relu(out)
```

하지만 `F(x)` 와 `x` 의 shape 이 다를 수 있습니다.

### 언제 shape 이 달라질까?

1. **Spatial dimension 변화**: `stride=2` 로 feature map 크기가 줄어들 때
2. **Channel 변화**: stage 가 바뀌거나 expansion 으로 채널 수가 늘어날 때

이럴 때 `build_downsample` 로 projection shortcut(1x1 conv + BN)을 만들어 identity 의 shape 을 맞춥니다.

```python
# src/clip_pytorch/resnet/blocks.py
def build_downsample(in_channels, out_channels, stride, norm_layer):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
        norm_layer(out_channels),
    )
```

`src/clip_pytorch/resnet/model.py` 의 `_make_layer` 는 다음 조건에서 downsample 을 만듭니다.

```python
downsample = None
if stride != 1 or self.in_channels != planes * block.expansion:
    downsample = build_downsample(self.in_channels, out_channels, stride, norm_layer)
```

## `_make_layer` 함수 이해하기

`ResNet._make_layer` 는 각 stage 를 만드는 핵심 함수입니다. (`src/clip_pytorch/resnet/model.py`)

```python
def _make_layer(self, block, planes, blocks, stride=1, norm_layer=None, zero_init_residual=False):
    norm_layer = norm_layer or nn.BatchNorm2d
    out_channels = planes * block.expansion

    downsample = None
    if stride != 1 or self.in_channels != out_channels:
        downsample = build_downsample(self.in_channels, out_channels, stride, norm_layer)

    layers = [self._make_block(block, self.in_channels, planes, stride=stride,
                               downsample=downsample, norm_layer=norm_layer,
                               zero_init_residual=zero_init_residual)]
    self.in_channels = out_channels

    for _ in range(1, blocks):
        layers.append(self._make_block(block, self.in_channels, planes, norm_layer=norm_layer))

    return nn.Sequential(*layers)
```

- 첫 번째 블록에서만 `stride` 와 `downsample` 이 적용됩니다.
- 나머지 블록은 같은 채널/해상도를 유지합니다.
- `ResNet.__init__` 은 `layer1`(planes=64, stride=1), `layer2`(128, stride=2),
  `layer3`(256, stride=2), `layer4`(512, stride=2) 순서로 호출합니다.

예를 들어 ResNet-50 의 `[3, 4, 6, 3]` 은:

| Stage | planes | blocks | stride | 출력 채널 | 출력 해상도 (224 입력) |
| --- | --- | --- | --- | --- | --- |
| `layer1` | 64 | 3 | 1 | 256 | 56x56 |
| `layer2` | 128 | 4 | 2 | 512 | 28x28 |
| `layer3` | 256 | 6 | 2 | 1024 | 14x14 |
| `layer4` | 512 | 3 | 2 | 2048 | 7x7 |

## 팩토리와 사용 예제

`src/clip_pytorch/resnet/factory.py` 는 표준 구성과 소문자 별칭을 제공합니다.

| 팩토리 | block | layers |
| --- | --- | --- |
| `ResNet18` / `resnet18` | `BasicBlock` | `[2, 2, 2, 2]` |
| `ResNet34` / `resnet34` | `BasicBlock` | `[3, 4, 6, 3]` |
| `ResNet50` / `resnet50` | `Bottleneck` | `[3, 4, 6, 3]` |
| `ResNet101` / `resnet101` | `Bottleneck` | `[3, 4, 23, 3]` |
| `ResNet152` / `resnet152` | `Bottleneck` | `[3, 8, 36, 3]` |

```python
import torch
from clip_pytorch import ResNet18, ResNet50
from clip_pytorch.resnet import BasicBlock, Bottleneck, ResNet, build_downsample

x = torch.randn(2, 3, 224, 224)

model = ResNet50(num_classes=10)
print(model(x).shape)                       # torch.Size([2, 10])

# 커스텀 4-stage 구조 (각 값은 1 이상의 정수, 정확히 4개)
small = ResNet(BasicBlock, [1, 1, 1, 1], num_classes=5)
print(small(x[:1]).shape)                   # torch.Size([1, 5])

# residual branch zero-init
deep = ResNet(Bottleneck, [3, 4, 6, 3], num_classes=1000, zero_init_residual=True)
```

## 입력 검증과 에러 처리

- 생성자에서 `block` 이 클래스가 아니면 `TypeError`,
  `layers` 가 4개 stage 가 아니거나 각 값이 1 미만이면 `ConfigError`(`ValueError` 하위 타입),
  `num_classes`/`num_channels` 가 1 미만이면 `ConfigError` 를 던집니다.
- `forward` 는 입력이 4차원 실수 텐서(`NCHW`)인지 확인하고,
  채널 수가 `num_channels` 와 다르면 `InputError`(`ValueError` 하위 타입)를 던집니다.
- 실수 dtype 이 아니면 `TypeError` 를 던집니다.
- `ResNet18(num_classes=10, channels=1)` 처럼 `channels` 인자로 입력 채널 수를 바꿀 수 있습니다.

```python
from clip_pytorch.common import ConfigError, InputError

try:
    ResNet(BasicBlock, [2, 2, 2], num_classes=10)     # stage 3개 -> ConfigError
except ConfigError as exc:
    print(exc)

try:
    ResNet50(num_classes=10)(torch.randn(2, 1, 224, 224))  # 채널 1 != 3
except InputError as exc:
    print(exc)
```

## 헷갈렸던 부분들

### Q1. expansion 이 뭐지?

A: Bottleneck 에서 최종 출력 채널이 중간 채널(`planes`)의 몇 배인지 나타냅니다.

- `BasicBlock`: `expansion = 1` (64 → 64 → 64)
- `Bottleneck`: `expansion = 4` (64 → 64 → 256)

### Q2. planes 는 뭐고 out_channels 는 뭐지?

A:

- `planes`: stage 의 중간 채널 수 (예: 64)
- 실제 출력 채널: `planes * block.expansion` (ResNet-50 의 stage 1 이면 64 * 4 = 256)

### Q3. 왜 첫 번째 블록만 stride=2 를 적용하나?

A: 한 stage 안에서 feature map 크기를 한 번만 줄이면 되기 때문입니다. 나머지 블록은 같은 크기를 유지합니다.

### Q4. `i_downsample` 이 코드에 안 보이는데?

A: 이전 노트북 구현의 `i_downsample` 이 `build_downsample` 함수와 `downsample` 인자로 정리되었습니다.
`ResNet._make_layer` 가 조건에 맞을 때만 `build_downsample(...)` 결과를 첫 블록에 넘깁니다.

## 테스트

```bash
# torch 가 설치된 환경에서 ResNet forward/경계값 테스트 실행
python -m unittest tests.test_models_torch -v
# 또는
pytest tests/test_models_torch.py -q
```

관련 문서: [`README.md`](README.md), [`Transformer_README.md`](Transformer_README.md),
[`docs/usage.md`](docs/usage.md).
