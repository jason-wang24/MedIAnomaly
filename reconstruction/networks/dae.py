
import torch
from torch import nn
import torch.nn.functional as F

from networks.unet import UNetConvBlock, UNetUpBlock


class DAE(nn.Module):
    def __init__(self, input_size=64, in_planes=1, base_width=16, expansion=1, mid_num=2048, latent_size=16,
                 en_num_layers=1, de_num_layers=1, padding=True, norm="group", up_mode='upconv'):
        super(DAE, self).__init__()
        _ = input_size, mid_num, en_num_layers, de_num_layers

        stem_channels = max(8, base_width * expansion)
        channels = [stem_channels, stem_channels * 2, stem_channels * 4, stem_channels * 8]

        self.down_path = nn.ModuleList()
        prev_channels = in_planes
        for ch in channels:
            self.down_path.append(UNetConvBlock(prev_channels, ch, padding=padding, norm=norm))
            prev_channels = ch

        bottleneck_channels = channels[-1] * 2
        self.bottleneck = UNetConvBlock(channels[-1], bottleneck_channels, padding=padding, norm=norm)

        self.up_path = nn.ModuleList()
        prev_channels = bottleneck_channels
        for ch in reversed(channels):
            self.up_path.append(UNetUpBlock(prev_channels, ch, up_mode=up_mode, padding=padding, norm=norm))
            prev_channels = ch

        self.noise_head = nn.Conv2d(channels[0], in_planes, kernel_size=1)
        self.latent_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(bottleneck_channels, latent_size)
        )

    def forward(self, x):
        x_in = x
        en_features = []

        for i, down in enumerate(self.down_path):
            x = down(x)
            en_features.append(x)
            x = F.avg_pool2d(x, 2)

        x = self.bottleneck(x)
        z = self.latent_head(x)

        de_features = []
        for i, up in enumerate(self.up_path):
            skip = en_features[-i - 1]
            x = up(x, skip)
            de_features.append(x)

        pred_noise = self.noise_head(x)
        x_hat = x_in - pred_noise

        return {'x_hat': x_hat, 'z': z, 'pred_noise': pred_noise,
                'en_features': en_features[:-1], 'de_features': de_features}
