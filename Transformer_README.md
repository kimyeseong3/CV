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
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        
        # sin, cos 함수로 위치마다 다른 값 생성
        div_term = torch.exp(torch.arange(0, d_model, 2) * 
                            -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        # 단어 embedding에 위치 정보를 더함
        return x + self.pe[:, :x.size(1)]
```

## Encoder와 Decoder의 차이

### Encoder
```python
class EncoderLayer(nn.Module):
    def forward(self, x, mask):
        # 1. Self-Attention (자기 자신 내에서 attention)
        x = x + self.self_attn(x, x, x, mask)
        # 2. Feed Forward
        x = x + self.feed_forward(x)
        return x
```

입력 문장을 이해하는 부분.

### Decoder
```python
class DecoderLayer(nn.Module):
    def forward(self, x, encoder_output, src_mask, tgt_mask):
        # 1. Masked Self-Attention (앞 단어들만 볼 수 있음)
        x = x + self.self_attn(x, x, x, tgt_mask)
        # 2. Cross-Attention (Encoder 정보 참고)
        x = x + self.cross_attn(x, encoder_output, encoder_output, src_mask)
        # 3. Feed Forward
        x = x + self.feed_forward(x)
        return x
```

**핵심 차이**: Decoder는 미래를 볼 수 없다 (Masked Attention)
- 번역할 때 다음 단어를 미리 보면 안 되니까!

## 간단한 예제

```python
# 모델 생성
model = make_model(src_vocab=1000, tgt_vocab=1000, N=6)

# 학습
for epoch in range(100):
    # 입력: "I love you" → 출력: "Je t'aime"
    src = encode_sentence("I love you")
    tgt = encode_sentence("Je t'aime")
    
    output = model(src, tgt, src_mask, tgt_mask)
    loss = criterion(output, tgt)
    
    loss.backward()
    optimizer.step()

# 추론
src = encode_sentence("I love you")
translation = model.translate(src)
# → "Je t'aime"
```


## 요약

- **Encoder**: 입력 문장 이해 (Self-Attention × N)
- **Decoder**: 번역 생성 (Masked Self-Attention + Cross-Attention × N)
- **핵심**: Attention으로 문장 전체를 동시에 보면서 중요한 부분에 집중


## 참고
- 논문: [Attention is All You Need](https://arxiv.org/abs/1706.03762)
- 코드: [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)
