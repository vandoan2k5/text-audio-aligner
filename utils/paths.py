import os
from pathlib import Path
from hparams import hparams as hp


class Paths:
    def __init__(self, data_path, tts_id=None, speaker=None):
        self.base = Path(hp.base_path)
        self.speaker = speaker
        self.tts_id = tts_id
        if speaker is not None:
            self.data = Path(data_path).expanduser().resolve()/speaker
        if tts_id is not None:
            self.tts_checkpoints = self.base/'checkpoints'/hp.speaker/f'{tts_id}'
            self.tts_latest_weights = self.tts_checkpoints/'latest_weights.pyt'
            self.tts_latest_optim = self.tts_checkpoints/'latest_optim.pyt'
            self.tts_log = self.tts_checkpoints/'log.txt'
        self.create_paths()

    def create_paths(self):
        if self.tts_id is not None:
            os.makedirs(self.tts_checkpoints, exist_ok=True)

    def get_tts_named_weights(self, name):
        return self.tts_checkpoints/f'{name}_weights.pyt'

    def get_tts_named_optim(self, name):
        return self.tts_checkpoints/f'{name}_optim.pyt'
