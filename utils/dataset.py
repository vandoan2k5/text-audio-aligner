import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from pathlib import Path
from utils import hparams as hp
from utils.log_util import get_logger

log = get_logger(__name__)


def train_bpe_tokenizer(dataset, vocab_size=16384, model_prefix="bpe_tokenizer"):
    """Train a sentencepiece BPE tokenizer on the dataset text."""
    import sentencepiece as spm
    import tempfile
    import os

    model_path = f"{model_prefix}.model"
    if os.path.exists(model_path):
        log.info(f"BPE model already exists at {model_path}, skipping training.")
        return model_path

    # Collect text samples for training
    log.info("Collecting text samples for BPE training...")
    text_file = f"{model_prefix}_train.txt"
    with open(text_file, "w", encoding="utf-8") as f:
        for i, sample in enumerate(dataset):
            f.write(sample["text"] + "\n")
            if i >= 10000:
                break

    log.info(f"Training BPE tokenizer with vocab_size={vocab_size}...")
    spm.SentencePieceTrainer.train(
        input=text_file,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        model_type="bpe",
        character_coverage=1.0,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
    )
    os.remove(text_file)
    log.info(f"BPE tokenizer saved to {model_path}")
    return model_path


class AudioTokenDataset(Dataset):
    """Dataset for text-to-audio-token alignment.

    Loads from HuggingFace dataset with 'text' and 'codes' fields.
    Uses sentencepiece BPE for text tokenization.
    """
    def __init__(self, samples, sp_model, max_text_len=512, max_audio_len=2000):
        self.samples = samples
        self.sp = sp_model
        self.max_text_len = max_text_len
        self.max_audio_len = max_audio_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        text = sample["text"]
        codes = sample["codes"]

        # Tokenize text with BPE
        text_ids = self.sp.encode(text, out_type=int)
        # Add BOS/EOS
        text_ids = [self.sp.bos_id()] + text_ids + [self.sp.eos_id()]

        # Truncate
        text_ids = text_ids[:self.max_text_len]
        codes = codes[:self.max_audio_len]

        text_ids = np.array(text_ids, dtype=np.int64)
        codes = np.array(codes, dtype=np.int64)

        return text_ids, codes, len(text_ids), len(codes)


def pad1d(x, max_len, pad_value=0):
    return np.pad(x, (0, max_len - len(x)), mode='constant', constant_values=pad_value)


def collate_audio_tokens(batch):
    """Collate function for audio token batches."""
    text_lens = np.array([x[2] for x in batch])
    audio_lens = np.array([x[3] for x in batch])
    max_text_len = max(text_lens)
    max_audio_len = max(audio_lens)

    text_ids = np.stack([pad1d(x[0], max_text_len, pad_value=0) for x in batch])
    audio_ids = np.stack([pad1d(x[1], max_audio_len, pad_value=0) for x in batch])

    text_ids = torch.tensor(text_ids).long()
    audio_ids = torch.tensor(audio_ids).long()
    text_lens = torch.tensor(text_lens).long()
    audio_lens = torch.tensor(audio_lens).long()

    return text_ids, text_lens, audio_ids, audio_lens


def get_audio_token_datasets(data_path, batch_size, streaming=True):
    """Create train/val/test dataloaders from HF dataset.

    Args:
        data_path: path to the HF dataset (e.g., "data/data")
        batch_size: batch size
        streaming: whether to use streaming mode
    """
    from datasets import load_dataset
    import sentencepiece as spm

    # Load dataset
    log.info(f"Loading dataset from {data_path}, streaming={streaming}...")
    ds = load_dataset(data_path, split="train", streaming=streaming)

    # Train or load BPE tokenizer
    model_prefix = str(Path(data_path).parent / "bpe_tokenizer")
    if streaming:
        # For streaming, we need to cache a sample to train BPE
        log.info("Streaming mode: collecting samples for BPE training...")
        samples_for_bpe = []
        for i, sample in enumerate(ds):
            samples_for_bpe.append(sample)
            if i >= 10000:
                break
        # Re-create the iterator for actual use
        ds = load_dataset(data_path, split="train", streaming=True)

        # Train BPE on collected samples
        train_bpe_tokenizer(samples_for_bpe, vocab_size=hp.text_vocab_size, model_prefix=model_prefix)
        # Filter out samples too long
        max_audio = getattr(hp, 'tts_max_audio_len', hp.tts_max_mel_len)
        samples_for_bpe = [s for s in samples_for_bpe
                          if len(s["codes"]) <= max_audio]
        all_samples = samples_for_bpe
    else:
        ds_list = list(ds)
        train_bpe_tokenizer(ds_list, vocab_size=hp.text_vocab_size, model_prefix=model_prefix)
        all_samples = ds_list

    # Load BPE model
    sp = spm.SentencePieceProcessor()
    sp.load(f"{model_prefix}.model")
    log.info(f"Loaded BPE model with vocab_size={sp.get_piece_size()}")

    # Split data
    random.seed(42)
    random.shuffle(all_samples)
    n = len(all_samples)
    n_train = int(0.9 * n)
    n_val = int(0.05 * n)

    train_samples = all_samples[:n_train]
    val_samples = all_samples[n_train:n_train + n_val]
    test_samples = all_samples[n_train + n_val:]

    log.info(f"Train: {len(train_samples)}, Val: {len(val_samples)}, Test: {len(test_samples)}")

    train_dataset = AudioTokenDataset(train_samples, sp)
    val_dataset = AudioTokenDataset(val_samples, sp) if val_samples else None
    test_dataset = AudioTokenDataset(test_samples, sp) if test_samples else None

    train_set = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_audio_tokens,
        num_workers=hp.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    val_set = None
    if val_dataset:
        val_set = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_audio_tokens,
            num_workers=hp.num_workers,
            pin_memory=False,
        )

    test_set = None
    if test_dataset:
        test_set = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_audio_tokens,
            num_workers=hp.num_workers,
            pin_memory=False,
        )

    return train_set, val_set, test_set


# Keep old classes for backward compatibility
class BinnedLengthSampler(Sampler):
    def __init__(self, lengths, batch_size, bin_size):
        _, self.idx = torch.sort(torch.tensor(lengths).long())
        self.batch_size = batch_size
        self.bin_size = bin_size
        assert self.bin_size % self.batch_size == 0

    def __iter__(self):
        idx = self.idx.numpy()
        bins = []
        for i in range(len(idx) // self.bin_size):
            this_bin = idx[i * self.bin_size:(i + 1) * self.bin_size]
            random.shuffle(this_bin)
            bins += [this_bin]
        random.shuffle(bins)
        binned_idx = np.stack(bins).reshape(-1)
        if len(binned_idx) < len(idx):
            last_bin = idx[len(binned_idx):]
            random.shuffle(last_bin)
            binned_idx = np.concatenate([binned_idx, last_bin])
        return iter(torch.tensor(binned_idx).long())

    def __len__(self):
        return len(self.idx)
