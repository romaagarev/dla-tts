import torch
from speechbrain.inference.TTS import Tacotron2
from torch import nn
from torch.nn.utils.rnn import pad_sequence


class AcousticModel(nn.Module):
    def __init__(
        self,
        source: str = "speechbrain/tts-tacotron2-ljspeech",
        savedir: str = "saved/acoustic_model",
        device: str = "cpu",
        max_decoder_steps: int | None = None,
    ):
        super().__init__()

        self.model = Tacotron2.from_hparams(
            source=source,
            savedir=savedir,
            run_opts={"device": device},
        )
        if max_decoder_steps is not None:
            self.model.mods.model.decoder.max_decoder_steps = max_decoder_steps
        self.model.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, text: str | list[str]) -> dict[str, torch.Tensor]:
        tokens, token_lengths, order = self._tokenize(text)
        spectrogram, spectrogram_length, _ = self.model.mods.model.infer(
            tokens, token_lengths
        )
        inverse_order = order.argsort()
        return {
            "spectrogram": spectrogram[inverse_order],
            "spectrogram_length": spectrogram_length[inverse_order],
        }

    @torch.no_grad()
    def forward_teacher_forcing(
        self,
        text: str | list[str],
        spectrogram: torch.Tensor,
        spectrogram_length: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        tokens, token_lengths, order = self._tokenize(text)
        spectrogram = spectrogram.to(tokens.device)
        spectrogram_length = spectrogram_length.to(tokens.device)
        _, predicted_spectrogram, _, _ = self.model.mods.model(
            (
                tokens,
                token_lengths,
                spectrogram[order],
                tokens.shape[1],
                spectrogram_length[order],
            )
        )
        return {
            "spectrogram": predicted_spectrogram[order.argsort()],
            "spectrogram_length": spectrogram_length,
        }

    def _tokenize(self, text: str | list[str]):
        if isinstance(text, str):
            text = [text]

        device = next(self.model.parameters()).device
        sequences = [
            torch.tensor(
                self.model.text_to_seq(item)[0], dtype=torch.long, device=device
            )
            for item in text
        ]
        token_lengths = torch.tensor(
            [len(sequence) for sequence in sequences], device=device
        )
        order = token_lengths.argsort(descending=True)
        tokens = pad_sequence(sequences, batch_first=True, padding_value=0)[order]
        return tokens, token_lengths[order], order
