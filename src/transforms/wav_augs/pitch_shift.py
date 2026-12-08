import torch_audiomentations
from torch import Tensor, nn


class PitchShift(nn.Module):
    def __init__(
        self,
        sample_rate=22050,
        min_semitones=-0.5,
        max_semitones=0.5,
        p=0.2,
    ):
        super().__init__()
        self._aug = torch_audiomentations.PitchShift(
            sample_rate=sample_rate,
            min_transpose_semitones=min_semitones,
            max_transpose_semitones=max_semitones,
            mode="per_example",
            output_type="tensor",
            p=p,
        )

    def forward(self, data: Tensor):
        return self._aug(data.unsqueeze(1)).squeeze(1)
