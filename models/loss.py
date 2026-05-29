import torch
from utils.tools import get_mask_from_lengths
import torch.nn.functional as F


def format_Wnt(N, T, g=0.2):
    n_items = torch.arange(0, N, device=N.device) / N
    t_items = torch.arange(0, T, device=N.device) / T
    w = 1 - torch.exp(-(n_items.unsqueeze(1) - t_items.unsqueeze(0))**2 / (2*g**2))
    return w


def guided_atten_loss_func(a, text_lens, mel_lens):
    loss = 0.0
    for i, (N, T) in enumerate(zip(text_lens, mel_lens)):
        w = format_Wnt(N, T).to(a.device)
        loss += torch.sum(a[i, :N, :T] * w)
    return loss / sum(mel_lens)


def duration_loss_func(d_pred, d_target, ilens):
    duration_masks = ~get_mask_from_lengths(ilens).to(d_pred.device)
    d_outs = d_pred.masked_select(duration_masks)
    ds = d_target.masked_select(duration_masks)
    return F.l1_loss(d_outs, ds)


def pe_loss_func(d_pred, d_target, ilens):
    duration_masks = ~get_mask_from_lengths(ilens).to(d_pred.device)
    d_target.requires_grad = False
    d_outs = d_pred.masked_select(duration_masks)
    ds = d_target.masked_select(duration_masks)
    return F.mse_loss(d_outs, ds)


def token_loss_func(logits, targets, audio_lens, ignore_index=0):
    """Cross-entropy loss for audio token prediction.

    Args:
        logits: (B, T_audio, vocab_size) raw token logits
        targets: (B, T_audio) target token IDs
        audio_lens: (B,) lengths of audio sequences
        ignore_index: padding index to ignore in loss
    """
    B, T, V = logits.shape
    # Build mask for valid positions
    audio_masks = ~get_mask_from_lengths(audio_lens, max_len=T).to(logits.device)
    # Reshape for cross-entropy: (B*T, V) and (B*T)
    logits_flat = logits.reshape(-1, V)
    targets_flat = targets.reshape(-1)
    loss = F.cross_entropy(
        logits_flat, targets_flat,
        ignore_index=ignore_index,
        reduction='none'
    )
    # Apply mask
    mask_flat = audio_masks.reshape(-1)
    loss = loss.masked_select(mask_flat)
    return loss.sum() / audio_lens.sum().float()


def mel_loss_func(mel_pred, mel_target, mel_lens):
    mel_masks = ~get_mask_from_lengths(mel_lens, max_len=mel_pred.shape[1]).to(mel_pred.device)
    mel_target = mel_target[:, :mel_masks.shape[1], :]
    mel_target.requires_grad = False
    mel_target = mel_target.masked_select(mel_masks.unsqueeze(-1))
    mel_pred = mel_pred.masked_select(mel_masks.unsqueeze(-1))
    return F.mse_loss(mel_pred, mel_target)
