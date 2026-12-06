from pathlib import Path
from speechbrain.inference.TTS import Tacotron2
import torch
from torch import nn



class AcousticModel(nn.Module):
    
    def __init__(
        self,
        source: str = "speechbrain/tts-tacotron2-ljspeech",
        savedir: str = "saved/acoustic_model",
        device: str = "cpu",
    ):
        super().__init__()

        self.model = Tacotron2.from_hparams(
            source=source,
            savedir=savedir,
            run_opts={"device": device},
        )
        self.model.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, text: str) -> dict[str, torch.Tensor]:
        spectrogram, spectrogram_length, _ = self.model.encode_text(text)
        return {
            "spectrogram": spectrogram,
            "spectrogram_length": spectrogram_length,
        }
