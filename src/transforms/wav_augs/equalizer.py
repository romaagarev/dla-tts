import random

import torch
import torchaudio.functional as F
from torch import Tensor, nn


class Equalizer(nn.Module):
    def __init__(
        self,
        sample_rate=22050,
        min_center_freq=200.0,
        max_center_freq=6000.0,
        min_gain_in_db=-3.0,
        max_gain_in_db=3.0,
        min_q=0.5,
        max_q=2.0,
        p=0.4,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.min_center_freq = min_center_freq
        self.max_center_freq = max_center_freq
        self.min_gain_in_db = min_gain_in_db
        self.max_gain_in_db = max_gain_in_db
        self.min_q = min_q
        self.max_q = max_q
        self.p = p

    def forward(self, data: Tensor):
        audio = []
        for waveform in data:
            if random.random() < self.p:
                waveform = F.equalizer_biquad(
                    waveform,
                    sample_rate=self.sample_rate,
                    center_freq=random.uniform(
                        self.min_center_freq, self.max_center_freq
                    ),
                    gain=random.uniform(self.min_gain_in_db, self.max_gain_in_db),
                    Q=random.uniform(self.min_q, self.max_q),
                )
            audio.append(waveform)
        return torch.stack(audio)
