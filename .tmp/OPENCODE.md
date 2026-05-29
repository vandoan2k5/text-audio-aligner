Training is running successfully with all three losses decreasing. Let me update the task list:
# Todos
[✓] Plan and present architecture changes for text-to-audio-token aligner
[✓] Install dependencies (sentencepiece for BPE, neucodec, datasets)
[✓] Update hparams.py and config/eden.json with audio token params
[✓] Modify models/components.py: MelEncoder → AudioTokenEncoder, Decocer → token logit output
[✓] Modify models/loss.py: Add token prediction cross-entropy loss
[✓] Modify models/edenTTS.py: Update forward/inference for token prediction + guided_attention_loss
[✓] Modify utils/dataset.py: New dataset loader for HF text+codes data
[✓] Modify train.py: Update training loop for token prediction
[✓] Test the changes with .venv/bin/python
+ Thought: 75ms
All changes implemented and verified. Here's a summary:
Changes Made
models/components.py
- MelEncoder → AudioTokenEncoder: Takes FSQ token IDs (B, T_audio) as input, uses nn.Embedding(65536, 512) to embed, then processes through ResConvBlock
- Decocer → TokenDecoder: Output layer changed from Linear(512, 80) to Linear(512, 65536) — outputs raw logits over audio vocabulary
models/edenTTS.py
- Forward now accepts text_ids + audio_ids (token sequences) instead of mel spectrograms
- Returns (log_dur_pred, log_dur_target, token_logits, alpha, reconst_alpha)
- Inference returns predicted_tokens via argmax(logits)
models/loss.py
- Added token_loss_func(logits, targets, audio_lens, ignore_index=0) — cross-entropy loss for token prediction
- Kept guided_atten_loss_func and duration_loss_func
utils/dataset.py
- New AudioTokenDataset + get_audio_token_datasets() loading from HuggingFace dataset with streaming
- Trains sentencepiece BPE tokenizer (vocab_size=16384) on the text corpus
- Collate pads both text_ids and audio_ids
train.py
- Training loop computes 3 losses: token_loss + duration_loss + guided_attention_loss
- Removed mel spectrogram references
config/eden.json
- audio_vocab_size: 65536, text_vocab_size: 16384
- guided_attention_loss_weight: 1.0
- batch_size: 4 (reduced for 65536-vocab output)
Training output
ave_token:11.10  token:11.05  ave_dur:0.95  dur:0.89  ave_guided_attn:0.56  guided_attn:0.54  loss:12.49
Running at ~2.3 steps/s on single GPU with batch_size=4.