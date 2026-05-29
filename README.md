# Text-Audio Token Aligner

Mô hình học sự alignment (sự ghép nối) giữa **text tokens** và **audio tokens** (NeuCodec FSQ codes). Given một đoạn text, mô hình dự đoán audio tokens tương ứng, từ đó có thể dùng NeuCodec decoder để tái tạo sóng âm thanh.

## Kiến trúc

```
Text (BPE tokens) ──→ TextEncoder ──→ text_key, text_value
                                              │
Audio tokens (FSQ codes) ──→ AudioTokenEncoder ──→ audio_h
                                              │
                        ScaledDotAttention(text_key, audio_h) ──→ alpha (alignment)
                                              │
                        DurationPredictor(text_value) ──→ log_dur_pred
                                              │
                        reconstruct_align ──→ reconst_alpha
                                              │
                        text_value × reconst_alpha ──→ text_value_expanded
                                              │
                        TokenDecoder ──→ token_logits (B, T_audio, 65536)
                                              │
                        CrossEntropy(logits, target) ──→ token_loss
```

**Thành phần chính:**
- **TextEncoder** (FFT blocks, 6 layers): mã hóa text BPE tokens → hidden states
- **AudioTokenEncoder** (Embedding + ResConvBlock, 3 layers): mã hóa FSQ codes → hidden states
- **ScaledDotAttention**: học sự alignment monotonic giữa text và audio
- **DurationPredictor** (Conv1d, 2 layers): dự đoán duration cho mỗi text token
- **TokenDecoder** (ResConvBlock + Linear, 6 layers): dự đoán audio token logits

## Dữ liệu

### Định dạng

Dataset từ HuggingFace, mỗi sample chứa:

```python
{
    "text": "In the Soviet Union during the 1920s, Yiddish...",
    "codes": [3254, 49895, 26484, 869, 23077, 27555, 20391, ...],
    "dnsmos": 3.0064,
    "duration": 5.67,
    "speaker": "EN_9eylmAUb-SQ_SPEAKER_00"
}
```

- `text`: văn bản gốc (tiếng Anh)
- `codes`: FSQ codes từ NeuCodec encoder, mỗi giá trị ∈ [0, 65535]

### NeuCodec FSQ Codes

```python
from neucodec import NeuCodec
import torch

model = NeuCodec.from_pretrained("neuphonic/neucodec")
model.eval()

# Encode: sóng âm → FSQ codes
audio = torch.randn(1, 1, 24000)  # (batch, channels, time)
codes = model.encode_code(audio)   # (1, 1, T) - giá trị ∈ [0, 65535]

# Decode: FSQ codes → sóng âm
recon = model.decode_code(codes)  # (1, 1, time_reconstructed)
```

## Cài đặt

```bash
# Clone repo
git clone <repo_url>
cd text-audio-aligner

# Tạo venv với uv
uv venv
source .venv/bin/activate

# Cài dependencies
uv pip install torch datasets neucodec sentencepiece librosa matplotlib huggingface-hub
```

## Huấn luyện

### Bước 1: Chuẩn bị dữ liệu

Đặt dataset vào thư mục `data/`. Dataset phải ở định dạng HuggingFace (parquet files) với cấu trúc:

```
data/
└── data/
    ├── 0000.parquet
    ├── 0001.parquet
    └── ...
```

Mỗi parquet file chứa các cột `text`, `codes`, và các metadata khác.

### Bước 2: Training BPE Tokenizer (tự động)

Khi chạy `train.py lần đầu`, BPE tokenizer sẽ được train tự động:

1. Load 10,000 samples từ dataset
2. Train sentencepiece BPE với `vocab_size=16384`
3. Lưu model tại `bpe_tokenizer.model`
4. Các lần chạy sau sẽ load lại model đã train

```python
# Quá trình train BPE (diễn ra tự động trong dataset.py)
import sentencepiece as spm

spm.SentencePieceTrainer.train(
    input='bpe_tokenizer_train.txt',
    model_prefix='bpe_tokenizer',
    vocab_size=16384,
    model_type='bpe',
    character_coverage=1.0,
    pad_id=0,    # padding token
    unk_id=1,    # unknown token
    bos_id=2,    # beginning of sentence
    eos_id=3,    # end of sentence
)
```

**Vocab size 16384** đủ để mã hóa tiếng Anh ở cấp word/subword. Bạn có thể thay đổi trong `config/eden.json`.

### Bước 3: Chạy Training

```bash
MPLBACKEND=agg .venv/bin/python train.py
```

**Training pipeline tự động:**
1. Load dataset từ `data/` (streaming mode để tiết kiệm RAM)
2. Load/train BPE tokenizer
3. Split data: 90% train, 5% val, 5% test
4. Tạo DataLoader với collate function (pad text_ids và audio_ids)
5. Train với 3 losses: `token_loss + duration_loss + guided_attention_loss`

### Bước 4: Monitor Training

```
| Epoch: 1/138 (180/2186)|ave_token:11.0013 token:10.9431 ave_dur:0.8290 dur:0.4383 ave_guided_attn:0.5546 guided_attn:0.5370 aveloss:12.3849 step:180.0 loss:11.9183  2.4 steps/s
```

| Chỉ số | Ý nghĩa |
|--------|---------|
| `token` | Cross-entropy loss giữa predicted và target audio tokens. Lý tưởng ≈ ln(65536) ≈ 11.09 (random). |
| `dur` | L1 loss giữa predicted và target duration. Càng thấp = dự đoán duration chính xác. |
| `guided_attn` | Guided attention loss, buộc alignment gần đường chéo. Càng thấp = alignment tốt. |
| `loss` | Tổng = `token_loss + dur_loss + guided_attn_loss` |
| `step` | Số batch đã train |

## Cấu hình

`config/eden.json`:

```json
{
    "batch_size": 4,
    "lr": 0.0001,
    "delta": 0.2,
    "n_channels": 512,

    "text_encoder_layers": 6,
    "text_encoder_hidden": 384,
    "text_encoder_dropout": 0.2,

    "decoder_layers": 6,
    "decoder_hidden": 512,
    "decoder_dropout": 0.1,
    "decoder_ksize": 5,
    "decoder_dilation": [1, 1, 1, 1, 1, 1],

    "audio_encoder_layers": 3,
    "audio_encoder_dropout": 0.1,
    "audio_encoder_ksize": 5,
    "audio_encoder_dilation": [1, 1, 1],

    "duration_predictor_ksize": 3,
    "duration_predictor_filter_zie": 256,
    "duration_predictor_dropout": 0.5,

    "audio_vocab_size": 65536,
    "text_vocab_size": 16384,
    "guided_attention_loss_weight": 1.0,
    "tts_max_audio_len": 1000,
    "num_workers": 1
}
```

**Tham số quan trọng:**
- `batch_size`: Giảm nếu OOM (65536 vocab output rất lớn). Với T4 16GB, dùng `batch_size=4`.
- `audio_vocab_size`: Phải trùng với FSQ codebook size (65536 cho NeuCodec).
- `text_vocab_size`: Vocab size của BPE tokenizer (16384 mặc định).
- `guided_attention_loss_weight`: Trọng số guided attention loss. Tăng nếu alignment kém.
- `tts_max_audio_len`: Giới hạn độ dài audio tokens. Giảm nếu OOM.

## Checkpoints

Checkpoints được lưu tại `checkpoints/ljs/tts_eden/`:

```
checkpoints/ljs/tts_eden/
├── latest_weights.pyt      # Weights mới nhất
├── latest_optim.pyt        # Optimizer state mới nhất
├── step_4000_weights.pyt   # Named checkpoint
├── log.txt                 # Training log
└── stats.txt               # Loss stats per step
```

**Lưu ý:** Khi đổi architecture, cần xóa checkpoint cũ vì `state_dict` không khớp.

## Inference

```python
import torch
from models.edenTTS import EdenTTS
from hparams import Hparams
import sentencepiece as spm

# Load model
hp = Hparams()
model = EdenTTS(hp)
model.load("checkpoints/ljs/tts_eden/latest_weights.pyt")
model.eval()

# Load BPE tokenizer
sp = spm.SentencePieceProcessor()
sp.load("bpe_tokenizer.model")

# Tokenize text
text = "Hello, how are you?"
text_ids = [sp.bos_id()] + sp.encode(text, out_type=int) + [sp.eos_id()]
text_ids = torch.tensor([text_ids]).long()

# Inference
predicted_tokens, logits = model.inference(text_ids)
print(f"Predicted audio tokens: {predicted_tokens.shape}")  # (1, T_audio)

# Decode với NeuCodec
from neucodec import NeuCodec
codec = NeuCodec.from_pretrained("neuphonic/neucodec")
fsq_codes = predicted_tokens.unsqueeze(0)  # (1, 1, T_audio)
audio_recon = codec.decode_code(fsq_codes)  # (1, 1, time)
```

## Cấu trúc thư mục

```
text-audio-aligner/
├── train.py              # Entry point
├── hparams.py            # Hyperparameters
├── config/eden.json      # Model config
├── models/
│   ├── edenTTS.py        # Main model
│   ├── components.py     # TextEncoder, AudioTokenEncoder, TokenDecoder, DurationPredictor
│   ├── layers.py         # ResConv1d, ResConvBlock, attention, alignment
│   ├── loss.py           # token_loss, guided_atten_loss, duration_loss
│   └── modules.py        # Conv, Linear
├── transformer/          # FFT encoder blocks
├── utils/
│   ├── dataset.py        # HF dataset + BPE tokenizer
│   ├── display.py        # Logging utilities
│   ├── tools.py          # Mask utilities
│   ├── checkpoints.py    # Save/restore
│   └── ...
└── .tmp/                 # Unused files (archived)
```

## Tài liệu tham khảo

- [EdenTTS](assets/edenTTS.pdf) - Paper gốc
- [NeuCodec](https://huggingface.co/neuphonic/neucodec) - Neural audio codec
- [SentencePiece](https://github.com/google/sentencepiece) - BPE tokenizer
