import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


class BatchPreprocessor(nn.Module):

    def __init__(
        self,
        dataset,
        instance_transforms,
        segment_size=44032,
        random_crop=True,
        context_frames=16,
    ):
        super().__init__()
        self.dataset = dataset
        self.wav_transforms = nn.ModuleDict(instance_transforms["wav_transforms"])
        self.spec_transforms = nn.ModuleDict(
            instance_transforms.get("spec_transforms", {})
        )
        self.segment_size = segment_size
        self.random_crop = random_crop
        self.context_frames = context_frames
        self.hop_length = self.wav_transforms["get_spectrogram"].config.hop_length
        self.pad_value = self.wav_transforms["get_spectrogram"].config.pad_value

    @torch.no_grad()
    def forward(self, batch, acoustic_model=None):
        for name, transform in self.wav_transforms.items():
            if name != "get_spectrogram":
                batch["audio"] = transform(batch["audio"])

        spectrograms = [
            self.wav_transforms["get_spectrogram"](
                audio[: int(length)].unsqueeze(0)
            )[0]
            for audio, length in zip(batch["audio"], batch["audio_length"])
        ]
        batch["spectrogram_length"] = torch.tensor(
            [spectrogram.shape[-1] for spectrogram in spectrograms],
            device=batch["audio"].device,
        )
        batch["target_spectrogram"] = pad_sequence(
            [spectrogram.transpose(0, 1) for spectrogram in spectrograms],
            batch_first=True,
            padding_value=self.pad_value,
        ).transpose(1, 2)
        batch.update(self.dataset.get_spectrogram(batch, acoustic_model))

        self._crop_segments(batch)

        for transform in self.spec_transforms.values():
            batch["spectrogram"] = transform(batch["spectrogram"])
        return batch

    def crop_audio(self, audio):
        start = self.context_frames * self.hop_length
        return audio[..., start : self.segment_size - start]

    def crop_spectrogram(self, spectrogram):
        start = self.context_frames
        frames = self.segment_size // self.hop_length - 2 * start + 1
        return spectrogram[..., start : start + frames]

    def process_generated_audio(self, audio):
        spectrogram = self.wav_transforms["get_spectrogram"](audio.squeeze(1))
        return {
            "generated_audio": self.crop_audio(audio),
            "generated_spectrogram": self.crop_spectrogram(spectrogram),
        }

    def _crop_segments(self, batch):
        frames_per_segment = self.segment_size // self.hop_length
        audio_segments = []
        spectrogram_segments = []
        target_spectrogram_segments = []
        for audio, audio_length, spectrogram in zip(
            batch["audio"],
            batch["audio_length"],
            batch["spectrogram"],
        ):
            max_start = (int(audio_length) - self.segment_size) // self.hop_length

            start = (
                int(torch.randint(max_start + 1, ()))
                if self.random_crop
                else 0
            )
            audio_start = start * self.hop_length
            audio_segments.append(audio[audio_start : audio_start + self.segment_size])
            spectrogram_segments.append(
                spectrogram[:, start : start + frames_per_segment]
            )
            target_spectrogram_segments.append(
                self.crop_spectrogram(
                    spectrogram[:, start : start + frames_per_segment + 1]
                )
            )

        batch["audio"] = torch.stack(audio_segments).unsqueeze(1)
        batch["spectrogram"] = torch.stack(spectrogram_segments)
        batch["target_spectrogram"] = torch.stack(target_spectrogram_segments)
        batch["audio"] = self.crop_audio(batch["audio"])
        batch["audio_length"] = torch.full_like(
            batch["audio_length"], batch["audio"].shape[-1]
        )
        batch["spectrogram_length"] = torch.full_like(
            batch["spectrogram_length"], frames_per_segment
        )
