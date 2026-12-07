# Transformer 구조 이해하기

"Attention is All You Need" 논문을 읽고, CLIP 의 text encoder 로 쓰이는
pre-LN Transformer 를 PyTorch 로 구현하며 정리한 문서입니다.

- 논문: <https://arxiv.org/abs/1706.03762>
- 구현 코드:
  - `src/clip_pytorch/transformer/layers.py` — `LayerNorm`, `QuickGELU`
  - `src/clip_pytorch/transformer/block.py` — `ResidualAttentionBlock`
  - `src/clip_pytorch/transformer/model.py` — `Transformer`
  - `src/clip_pytorch/common/masking.py` — `build_causal_mask`

## 기본 아이디어

- **RNN**: 문장을 앞에서부터 순서대로 읽으므로 느리고, 긴 문맥에서 정보가 희석됩니다.
- **Transformer**: 문장 전체를 한 번에 보고, 각 토큰이 어느 토큰에 집중할지(attention) 계산합니다.
  병렬화가 잘 되고 문맥 파악이 안정적입니다.

## 전체 구조

원 논문의 Encoder/Decoder 구조를 CLIP 은 **text encoder 하나**로 단순화해 사용합니다.

```
토큰 ID (batch, context_length)
  → Token Embedding + Positional Embedding
  → ResidualAttentionBlock × layers (causal attention mask)
  → LayerNorm → EOT 토큰 선택 → Linear projection
  → 텍스트 임베딩 (batch, embed_dim)
```

`Transformer` 의 입출력 shape 은 `(sequence, batch, width)` 입니다.
CLIP 내부에서는 `(batch, context_length, width)` 를 transpose 해서 넣습니다.

## 핵심 구성요소

### 1. Scaled Dot-Product Attention

```python
scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
attention_weights = F.softmax(scores, dim=-1)
output = torch.matmul(attention_weights, value)
```

- query 와 key 의 내적으로 관련도를 계산하고 `sqrt(d_k)` 로 스케일링합니다.
- `softmax` 로 확률 가중치를 만든 뒤 value 에 곱합니다.
- 구현에서는 `nn.MultiheadAttention` 을 사용합니다(`ResidualAttentionBlock.attention`).

### 2. Multi-Head Attention

- `width` 를 `heads` 개로 나눠 여러 관점에서 attention 을 계산합니다.
- 구현에서는 `heads` 가 `width` 를 나누어 떨어뜨려야 하며,
  아니면 생성 시 `ConfigError` 를 던집니다.

### 3. Feed Forward + QuickGELU

`ResidualAttentionBlock.mlp` 는 `c_fc → gelu → c_proj` 구조입니다.

- `c_fc`: `width` → `width * 4`
- `QuickGELU`: CLIP 이 사용하는 sigmoid 근사 GELU, `x * sigmoid(1.702 * x)`
- `c_proj`: `width * 4` → `width`

`LayerNorm` 은 정규화를 fp32 로 수행한 뒤 입력 dtype 으로 되돌려 fp16/bf16 학습 안정성을 높입니다.

### 4. Positional Embedding

Transformer 는 순서 정보를 내장하지 않으므로 위치 임베딩을 더해줍니다.
CLIP 의 `CLIP` 모델은 `positional_embedding` 파라미터(`context_length × width`)를
토큰 임베딩에 더합니다. (`src/clip_pytorch/clip/model.py`)

### 5. Pre-LN ResidualAttentionBlock

`src/clip_pytorch/transformer/block.py` 의 한 블록은 pre-LN 구조입니다.

```python
class ResidualAttentionBlock(nn.Module):
    def forward(self, x):
        x = x + self.attention(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x
```

- `x` shape 은 `(sequence, batch, width)` 3차원 실수 텐서입니다.
- `attn_mask` 가 있으면 `attention` 호출 시 입력의 dtype/device 에 맞춰 전달합니다.
- 마지막 차원이 `d_model(width)` 과 다르면 `InputError` 를 던집니다.

## Causal Attention Mask

CLIP 의 text encoder 는 각 토큰이 자기 자신과 이전 토큰만 볼 수 있어야 합니다.
`clip_pytorch.common.build_causal_mask(length)` 가 `(length, length)` 상삼각 `-inf` 마스크를 만듭니다.

```python
from clip_pytorch.common import build_causal_mask

mask = build_causal_mask(4)
# [[0, -inf, -inf, -inf],
#  [0,    0, -inf, -inf],
#  [0,    0,    0, -inf],
#  [0,    0,    0,    0]]
```

- `length` 는 1 이상의 정수여야 합니다(`ConfigError`/`TypeError`).
- `CLIP.build_attention_mask()` 도 내부적으로 이 함수를 호출합니다.

## Transformer 사용법

```python
import torch
from clip_pytorch import Transformer
from clip_pytorch.common import build_causal_mask

# 1) 일반 Transformer block 스택
transformer = Transformer(width=512, layers=12, heads=8)
x = torch.randn(77, 2, 512)       # (sequence, batch, width)
print(transformer(x).shape)       # torch.Size([77, 2, 512])

# 2) causal mask 를 직접 지정
causal = Transformer(
    width=512,
    layers=12,
    heads=8,
    attn_mask=build_causal_mask(77),
)
print(causal(x).shape)            # torch.Size([77, 2, 512])
```

하위 패키지에서 직접 import 할 수도 있습니다.

```python
from clip_pytorch.transformer import (
    LayerNorm,
    QuickGELU,
    ResidualAttentionBlock,
    Transformer,
)

block = ResidualAttentionBlock(d_model=64, n_head=4)
print(block(torch.randn(8, 2, 64)).shape)   # torch.Size([8, 2, 64])
```

## 입력 검증과 에러 처리

| 상황 | 예외 |
| --- | --- |
| `width`/`layers`/`heads` 가 1 미만 | `ConfigError` (`ValueError`) |
| `width` 가 `heads` 로 나누어 떨어지지 않음 | `ConfigError` (`ValueError`) |
| `attn_mask` 가 2차원 정사각 텐서가 아님 | `TypeError` / `ValueError` |
| 입력이 3차원 실수 텐서가 아님 | `TypeError` |
| 입력 마지막 차원이 `width` 와 다름 | `InputError` (`ValueError`) |

```python
from clip_pytorch import Transformer
from clip_pytorch.common import ConfigError, InputError

try:
    Transformer(width=64, layers=2, heads=3)    # 64 % 3 != 0
except ConfigError as exc:
    print(exc)

model = Transformer(width=64, layers=2, heads=4)
try:
    model(torch.randn(8, 2, 32))                # width 불일치
except InputError as exc:
    print(exc)
```

## 원 논문의 Encoder/Decoder와 비교

CLIP 은 번역용 Decoder 대신 text encoder 만 사용합니다.

- **Encoder block**: Self-Attention + Feed Forward (`ResidualAttentionBlock`)
- **CLIP text encoder**: causal mask 를 씌운 Encoder 를 쌓아
  마지막 EOT 토큰 위치의 representation 을 문장 전체 표현으로 사용
- Cross-Attention(Decoder)은 CLIP 에 포함되지 않습니다.

## 테스트

```bash
# torch 가 설치된 환경에서 Transformer/CLIP 테스트 실행
python -m unittest tests.test_models_torch -v
# 또는
pytest tests/test_models_torch.py -q
```

## 참고

- 논문: [Attention is All You Need](https://arxiv.org/abs/1706.03762)
- CLIP 논문: [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)
- 관련 문서: [`README.md`](README.md), [`ResNet_README.md`](ResNet_README.md),
  [`docs/usage.md`](docs/usage.md)
