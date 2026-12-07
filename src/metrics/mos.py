from inspect import signature

import librosa

from nisqa.NISQA_lib import NISQA

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from src.metrics.base_metric import BaseMetric


class MOSMetric(BaseMetric):
    def __init__(self, name="MOS", device="cpu", model_dir="saved/nisqa"):

        super().__init__(name=name)
        self.device = torch.device(device)
        checkpoint = torch.hub.load_state_dict_from_url(
            "https://raw.githubusercontent.com/gabrielmittag/NISQA/master/weights/nisqa_tts.tar",
            model_dir=model_dir,
            map_location="cpu",
            weights_only=True,
        )
        self.config = checkpoint["args"]
        self.model = NISQA(
            **{
                key: value
                for key, value in self.config.items()
                if key in signature(NISQA).parameters
            }
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.requires_grad_(False)
        self.model.eval()

    @torch.no_grad()
    def __call__(self, generated_audio, audio_length, sample_rate, **batch):

        sample_rate = int(sample_rate)
        segments = []
        for audio, length in zip(
            generated_audio.detach().cpu(), audio_length, strict=True
        ):
            spectrogram = librosa.feature.melspectrogram(
                y=audio[0, : int(length)].numpy(),
                sr=sample_rate,
                n_fft=self.config["ms_n_fft"],
                hop_length=int(sample_rate * self.config["ms_hop_length"]),
                win_length=int(sample_rate * self.config["ms_win_length"]),
                window="hann",
                center=True,
                pad_mode="reflect",
                power=1.0,
                n_mels=self.config["ms_n_mels"],
                fmin=0.0,
                fmax=self.config["ms_fmax"],
                htk=False,
                norm="slaney",
            )
            spectrogram = librosa.amplitude_to_db(
                spectrogram, ref=1.0, amin=1e-4, top_db=80.0
            )
            spectrogram, _ = segment_specs(
                None,
                spectrogram,
                self.config["ms_seg_length"],
                self.config["ms_seg_hop_length"],
            )
            segments.append(spectrogram)

        lengths = torch.tensor(
            [segment.shape[0] for segment in segments], device=self.device
        )
        spectrograms = pad_sequence(segments, batch_first=True).to(self.device)
        return self.model(spectrograms, lengths).mean().item()


def segment_specs(x, seg_length, seg_hop=1, max_length=None):

    if seg_length % 2 == 0:
        raise ValueError('seg_length must be odd! (seg_lenth={})'.format(seg_length))
    if not torch.is_tensor(x):
        x = torch.tensor(x)
    n_wins = x.shape[1]-(seg_length-1)
    
    # broadcast magic to segment melspec
    idx1 = torch.arange(seg_length)
    idx2 = torch.arange(n_wins)
    idx3 = idx1.unsqueeze(0) + idx2.unsqueeze(1)
    x = x.transpose(1,0)[idx3,:].unsqueeze(1).transpose(3,2)

    if seg_hop>1:
        x = x[::seg_hop,:]
        n_wins = int(np.ceil(n_wins/seg_hop))

    if max_length is not None:
        x_padded = torch.zeros((max_length, x.shape[1], x.shape[2], x.shape[3]))
        x_padded[:n_wins,:] = x
        x = x_padded

    return x, np.array(n_wins)
