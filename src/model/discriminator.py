import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.parametrizations import spectral_norm, weight_norm


class DiscriminatorP(nn.Module):

    def __init__(self, period, kernel_size=5, stride=3):
        super().__init__()
        self.period = period
        self.convs = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv2d(1, 32, (kernel_size, 1), (stride, 1), padding=(2, 0))
                ),
                weight_norm(
                    nn.Conv2d(32, 128, (kernel_size, 1), (stride, 1), padding=(2, 0))
                ),
                weight_norm(
                    nn.Conv2d(128, 512, (kernel_size, 1), (stride, 1), padding=(2, 0))
                ),
                weight_norm(
                    nn.Conv2d(
                        512, 1024, (kernel_size, 1), (stride, 1), padding=(2, 0)
                    )
                ),
                weight_norm(nn.Conv2d(1024, 1024, (kernel_size, 1), padding=(2, 0))),
            ]
        )
        self.conv_post = weight_norm(nn.Conv2d(1024, 1, (3, 1), padding=(1, 0)))

    def forward(self, x):
        batch, channels, length = x.shape
        n_pad = (-length) % self.period
        if n_pad:
            x = F.pad(x, (0, n_pad), mode="reflect")
        x = x.reshape(batch, channels, (length + n_pad) // self.period, self.period)

        feature_maps = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            feature_maps.append(x)
        x = self.conv_post(x)
        feature_maps.append(x)
        return torch.flatten(x, 1), feature_maps


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.discriminators = nn.ModuleList(
            [DiscriminatorP(period) for period in (2, 3, 5, 7, 11)]
        )

    def forward(self, y_real, y_generated):
        real_scores, generated_scores = [], []
        real_maps, generated_maps = [], []
        for discriminator in self.discriminators:
            real_score, real_map = discriminator(y_real)
            generated_score, generated_map = discriminator(y_generated)
            real_scores.append(real_score)
            generated_scores.append(generated_score)
            real_maps.append(real_map)
            generated_maps.append(generated_map)
        return real_scores, generated_scores, real_maps, generated_maps


class DiscriminatorS(nn.Module):

    def __init__(self, use_spectral_norm=False):
        super().__init__()
        norm = spectral_norm if use_spectral_norm else weight_norm
        self.convs = nn.ModuleList(
            [
                norm(nn.Conv1d(1, 128, 15, padding=7)),
                norm(nn.Conv1d(128, 128, 41, stride=2, groups=4, padding=20)),
                norm(nn.Conv1d(128, 256, 41, stride=2, groups=16, padding=20)),
                norm(nn.Conv1d(256, 512, 41, stride=4, groups=16, padding=20)),
                norm(nn.Conv1d(512, 1024, 41, stride=4, groups=16, padding=20)),
                norm(nn.Conv1d(1024, 1024, 41, groups=16, padding=20)),
                norm(nn.Conv1d(1024, 1024, 5, padding=2)),
            ]
        )
        self.conv_post = norm(nn.Conv1d(1024, 1, 3, padding=1))

    def forward(self, x):
        feature_maps = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            feature_maps.append(x)
        x = self.conv_post(x)
        feature_maps.append(x)
        return torch.flatten(x, 1), feature_maps


class MultiScaleDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.discriminators = nn.ModuleList(
            [DiscriminatorS(use_spectral_norm=True), DiscriminatorS(), DiscriminatorS()]
        )
        self.meanpools = nn.ModuleList(
            [nn.AvgPool1d(4, 2, padding=2), nn.AvgPool1d(4, 2, padding=2)]
        )

    def forward(self, y_real, y_generated):
        real_scores, generated_scores = [], []
        real_maps, generated_maps = [], []
        for i, discriminator in enumerate(self.discriminators):
            if i:
                y_real = self.meanpools[i - 1](y_real)
                y_generated = self.meanpools[i - 1](y_generated)
            real_score, real_map = discriminator(y_real)
            generated_score, generated_map = discriminator(y_generated)
            real_scores.append(real_score)
            generated_scores.append(generated_score)
            real_maps.append(real_map)
            generated_maps.append(generated_map)
        return real_scores, generated_scores, real_maps, generated_maps
