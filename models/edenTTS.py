#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from typing import Dict, Tuple
from models.abtract_model import AbstractModel
from .components import *
from utils.net_utils import parameter_count, make_non_pad_mask
from hparams import Hparams

logging = get_logger(__name__)


class EdenTTS(AbstractModel):
    def __init__(
        self,
        h: Hparams,
        nonlinear_activation="LeakyReLU",
        nonlinear_activation_params={"negative_slope": 0.1},
        use_weight_norm=True,
        duration_offset=1.0,
    ):
        super().__init__()
        self.duration_offset = duration_offset
        self.delta = h.delta

        self.text_encoder = TextEncoder(
            n_channels=h.n_channels,
            encoder_layer=h.text_encoder_layers,
            encoder_hidden=h.text_encoder_hidden,
            encoder_dropout=h.text_encoder_dropout,
            vocab_size=h.text_vocab_size
        )

        self.audio_encoder = AudioTokenEncoder(
            audio_vocab_size=h.audio_vocab_size,
            n_channels=h.n_channels,
            nonlinear_activation=nonlinear_activation,
            nonlinear_activation_params=nonlinear_activation_params,
            dropout_rate=h.audio_encoder_dropout,
            n_audio_encoder_layer=h.audio_encoder_layers,
            k_size=h.audio_encoder_ksize,
            use_weight_norm=use_weight_norm,
            dilations=h.audio_encoder_dilation
        )

        self.duration_predictor = DurationPredictor(
            idim=h.n_channels,
            filter_size=h.duration_predictor_filter_zie,
            ksize=h.duration_predictor_ksize,
            dropout=h.duration_predicotr_dropout
        )

        self.decoder = TokenDecoder(
            idim=h.n_channels,
            encoder_hidden=h.decoder_hidden,
            n_decoder_layer=h.decoder_layers,
            k_size=h.decoder_ksize,
            nonlinear_activation=nonlinear_activation,
            nonlinear_activation_params=nonlinear_activation_params,
            dropout_rate=h.decoder_dropout,
            use_weight_norm=use_weight_norm,
            audio_vocab_size=h.audio_vocab_size,
            dialations=h.decoder_dilation
        )

        te = parameter_count(self.text_encoder)
        ae = parameter_count(self.audio_encoder)
        de = parameter_count(self.decoder)
        du = parameter_count(self.duration_predictor)
        logging.info(
            f"tol_params: {parameter_count(self)}, "
            f"text_encoder:{te}, audio_encoder:{ae}, "
            f"decoder:{de}, dur:{du}, "
            f"tol_infer:{te + de + du}"
        )

    def forward(
        self,
        text_ids: torch.Tensor,
        text_lengths: torch.Tensor,
        audio_ids: torch.Tensor,
        audio_lens: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Forward propagations.
        Args:
            text_ids: Batch of padded text token ids (B, T_text).
            text_lengths: Batch of text lengths (B,).
            audio_ids: Batch of padded audio token ids (B, T_audio).
            audio_lens: Batch of audio lengths (B,).
        Returns:
            Tuple of (log_dur_pred, log_dur_target, token_logits, alpha, reconst_alpha)
        """
        if self.training:
            self.step += 1
        device = text_ids.device

        text_key, text_value = self.text_encoder(text_ids, text_lengths)
        audio_h = self.audio_encoder(audio_ids)

        alpha = scaled_dot_attention(
            key=text_key, key_lens=text_lengths,
            query=audio_h, query_lens=audio_lens,
        )

        # Duration from soft alignment
        dur0 = torch.sum(alpha, dim=-1)
        e = torch.cumsum(dur0, dim=-1)
        e = e - dur0 / 2
        reconst_alpha = reconstruct_align_from_aligned_position(
            e, mel_lens=audio_lens, text_lens=text_lengths, delta=self.delta
        )

        # Duration prediction
        log_dur_pred = self.duration_predictor(text_value)
        log_dur_target = torch.log(dur0.detach() + self.duration_offset)

        # Expand text values using reconstructed alignment
        audio_mask = ~make_non_pad_mask(audio_lens).to(device)
        text_value_expanded = torch.bmm(
            text_value.transpose(1, 2), reconst_alpha
        )
        _tmp_mask = audio_mask.unsqueeze(1).repeat(1, text_value.size(2), 1)
        text_value_expanded = text_value_expanded.masked_fill(_tmp_mask, 0.0)

        # Decode to token logits
        token_logits = self.decoder(text_value_expanded)

        return log_dur_pred, log_dur_target, token_logits, alpha, reconst_alpha

    def inference(
        self,
        text_ids: torch.Tensor,
        delta=None,
        d_control=1
    ):
        """Inference.
        Args:
            text_ids: Batch of padded text token ids (1, T_text).
            d_control: duration adjust parameter
            delta: hyperparameter for monotonic alignment reconstruction
        """
        if delta is None:
            delta = self.delta
        self.eval()
        with torch.no_grad():
            text_value = self.text_encoder.inference(text_ids)
            dur = self.duration_predictor.inference(text_value) * d_control
            if torch.sum(dur) / dur.size(0) < 1:
                dur = 4 * torch.ones_like(dur)
                logging.warn("predicted too short duration, using dummy ones")
            e = torch.cumsum(dur, dim=1) - dur / 2
            alpha = reconstruct_align_from_aligned_position(
                e, mel_lens=None, text_lens=None, delta=delta
            )
            text_value_expanded = torch.bmm(
                text_value.transpose(1, 2), alpha
            )
            token_logits = self.decoder(text_value_expanded)
            predicted_tokens = torch.argmax(token_logits, dim=-1)
        self.train()
        return predicted_tokens, token_logits
