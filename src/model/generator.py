import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.parametrize import remove_parametrizations
from torch.nn.utils.parametrizations import weight_norm


def _get_padding(kernel_size, dilation=1):
    return (kernel_size - 1) * dilation // 2


def _init_weights(module):
    if isinstance(module, (nn.Conv1d, nn.ConvTranspose1d)):
        nn.init.normal_(module.weight, mean=0.0, std=0.01)


class ResBlock(nn.Module):

    def __init__(self, channels, kernel_size=3, dilation=(1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv1d(
                        channels,
                        channels,
                        kernel_size,
                        dilation=d,
                        padding=_get_padding(kernel_size, d),
                    )
                )
                for d in dilation
            ]
        )
        self.convs2 = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv1d(
                        channels,
                        channels,
                        kernel_size,
                        padding=_get_padding(kernel_size),
                    )
                )
                for _ in dilation
            ]
        )
        self.convs1.apply(_init_weights)
        self.convs2.apply(_init_weights)

    def forward(self, x):
        for conv1, conv2 in zip(self.convs1, self.convs2):
            residual = F.leaky_relu(x, 0.1)
            residual = conv1(residual)
            residual = F.leaky_relu(residual, 0.1)
            residual = conv2(residual)
            x = x + residual
        return x

    def remove_weight_norm(self):
        for conv in self.convs1:
            remove_parametrizations(conv, "weight", leave_parametrized=True)
        for conv in self.convs2:
            remove_parametrizations(conv, "weight", leave_parametrized=True)


class Generator(nn.Module):

    def __init__(
        self,
        n_mels=80,
        upsample_initial_channel=512,
        upsample_rates=(8, 8, 2, 2),
        upsample_kernel_sizes=(16, 16, 4, 4),
        resblock_kernel_sizes=(3, 7, 11),
        resblock_dilation_sizes=((1, 3, 5), (1, 3, 5), (1, 3, 5)),
    ):
        super().__init__()
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)
        self.conv_pre = weight_norm(
            nn.Conv1d(n_mels, upsample_initial_channel, 7, padding=3)
        )
        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()

        channels = upsample_initial_channel
        for rate, kernel_size in zip(upsample_rates, upsample_kernel_sizes):
            self.ups.append(
                weight_norm(
                    nn.ConvTranspose1d(
                        channels,
                        channels // 2,
                        kernel_size,
                        stride=rate,
                        padding=(kernel_size - rate) // 2,
                    )
                )
            )
            channels //= 2
            for kernel_size, dilation in zip(
                resblock_kernel_sizes, resblock_dilation_sizes
            ):
                self.resblocks.append(ResBlock(channels, kernel_size, dilation))

        self.conv_post = weight_norm(nn.Conv1d(channels, 1, 7, padding=3))
        self.ups.apply(_init_weights)
        self.conv_post.apply(_init_weights)

    def forward(self, x):
        x = self.conv_pre(x)
        for i, upsample in enumerate(self.ups):
            x = F.leaky_relu(x, 0.1)
            x = upsample(x)
            start = i * self.num_kernels
            branches = [self.resblocks[start + j](x) for j in range(self.num_kernels)]
            x = sum(branches) / self.num_kernels
        x = F.leaky_relu(x)
        return torch.tanh(self.conv_post(x))

    def remove_weight_norm(self):
        for upsample in self.ups:
            remove_parametrizations(upsample, "weight", leave_parametrized=True)
        for resblock in self.resblocks:
            resblock.remove_weight_norm()
        remove_parametrizations(self.conv_pre, "weight", leave_parametrized=True)
        remove_parametrizations(self.conv_post, "weight", leave_parametrized=True)
