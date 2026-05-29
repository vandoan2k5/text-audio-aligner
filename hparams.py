import os
import json
from pathlib import Path


class Hparams(object):
    def __init__(self, data=None):
        self.config_file = "config/eden.json"
        if data is not None:
            self.config_file = data
        print(f"config_file: {self.config_file}")

        self.text_vocab_size = 16384
        self.audio_vocab_size = 65536

        self.tts_max_steps = 300_000
        self.tts_max_mel_len = 1500
        self.tts_bin_lengths = True
        self.tts_checkpoint_every = 400_00
        self.tts_show_info_every = 2
        self.lr = 1e-4
        self.batch_size = 96

        self.use_postnet = False
        self.speaker = "ljs"
        self.base_path = './'
        self.data_path = os.path.join("./", 'data')

        self.delta = 0.2
        self.n_channels = 512
        self.text_encoder_layers = 5
        self.text_encoder_dropout = 0.2
        self.text_encoder_hidden = 384

        self.decoder_dropout = 0.2
        self.decoder_layers = 6
        self.decoder_ksize = 5
        self.decoder_dilation = [1, 2, 2, 2, 1, 1]
        self.decoder_hidden = 512

        self.audio_encoder_layers = 4
        self.audio_encoder_dilation = [1, 2, 2, 3]
        self.audio_encoder_ksize = 5
        self.audio_encoder_dropout = 0.1

        self.duration_predictor_ksize = 3
        self.duration_predictor_filter_zie = 256
        self.duration_predicotr_dropout = 0.5

        self.guided_attention_loss_weight = 1.0
        self.pos_embed_scheme = "none"
        self.num_workers = 1

        if os.path.exists(self.config_file):
            tag = Path(self.config_file).stem
            with open(self.config_file, 'r', encoding="utf-8") as fhand:
                data = json.load(fhand)
            for key, value in data.items():
                setattr(self, key, value)
        else:
            raise Exception("empty config file")
        self.tts_model_id = f"tts_{tag}"


hparams = Hparams()
