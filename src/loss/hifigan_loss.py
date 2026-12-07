from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn


class HiFiGANLoss(nn.Module):
    def __init__(self, feature_weight=2.0, mel_weight=45.0):
        super().__init__()
        self.feature_weight = feature_weight
        self.mel_weight = mel_weight

    def forward(
        self,
        audio,
        generated_audio,
        mpd,
        msd,
        step,
        spectrogram=None,
        generated_spectrogram=None,
    ):
        audio = audio.detach()
        if step == "discriminator":
            generated_audio = generated_audio.detach()
            real_mpd, generated_mpd, _, _ = mpd(audio, generated_audio)
            real_msd, generated_msd, _, _ = msd(audio, generated_audio)
            loss_mpd = discriminator_loss(real_mpd, generated_mpd)
            loss_msd = discriminator_loss(real_msd, generated_msd)
            loss = loss_mpd + loss_msd
            return {
                "loss": loss,
                "loss_discriminator": loss,
                "loss_discriminator_mpd": loss_mpd,
                "loss_discriminator_msd": loss_msd,
            }

        with self._freeze_discriminators(mpd, msd):
            _, generated_mpd, real_features_mpd, generated_features_mpd = mpd(
                audio, generated_audio
            )
            _, generated_msd, real_features_msd, generated_features_msd = msd(
                audio, generated_audio
            )

        loss_mpd = generator_loss(generated_mpd)
        loss_msd = generator_loss(generated_msd)
        loss_feature_mpd = feature_loss(
            real_features_mpd, generated_features_mpd, weight=self.feature_weight
        )
        loss_feature_msd = feature_loss(
            real_features_msd, generated_features_msd, weight=self.feature_weight
        )
        loss_mel = mel_loss(spectrogram, generated_spectrogram, weight=self.mel_weight)
        loss = loss_mpd + loss_msd + loss_feature_mpd + loss_feature_msd + loss_mel
        return {
            "loss": loss,
            "loss_generator": loss,
            "loss_generator_mpd": loss_mpd,
            "loss_generator_msd": loss_msd,
            "loss_feature_mpd": loss_feature_mpd,
            "loss_feature_msd": loss_feature_msd,
            "loss_mel": loss_mel,
        }

    @contextmanager
    def _freeze_discriminators(self, *discriminators):
        parameters = [
            (parameter, parameter.requires_grad)
            for discriminator in discriminators
            for parameter in discriminator.parameters()
        ]
        for parameter, _ in parameters:
            parameter.requires_grad_(False)
        yield
        for parameter, requires_grad in parameters:
            parameter.requires_grad_(requires_grad)


def discriminator_loss(disc_real_outputs, disc_generated_outputs):
    loss = 0
    for real, generated in zip(disc_real_outputs, disc_generated_outputs, strict=True):
        real_loss = (1 - real).square().mean()
        generated_loss = generated.square().mean()
        loss = loss + real_loss + generated_loss
    return loss


def generator_loss(disc_outputs):
    return sum((1 - output).square().mean() for output in disc_outputs)


def feature_loss(real_features, generated_features, weight=2.0):
    loss = 0
    for real_layers, generated_layers in zip(
        real_features, generated_features, strict=True
    ):
        for real, generated in zip(real_layers, generated_layers, strict=True):
            loss = loss + F.l1_loss(generated, real.detach())
    return weight * loss


def mel_loss(mel_real: torch.Tensor, mel_generated: torch.Tensor, weight=45.0):
    return weight * F.l1_loss(mel_generated, mel_real.detach())
