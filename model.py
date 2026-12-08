from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v3_small


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )


class EnvMapStudent(nn.Module):
    """Predict log(1 + linear HDR radiance) in equirectangular layout.

    Input:  [B, 3, input_size, input_size], RGB in [0, 1].
    Output: [B, 3, map_height, map_width], log(1 + radiance).

    The MobileNet encoder keeps spatial image features. The decoder starts at
    8x16 and upsamples to the requested map size (2:1 by default).
    """

    def __init__(
        self,
        map_height: int = 256,
        map_width: int = 512,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        weights = "DEFAULT" if pretrained else None
        self.encoder = mobilenet_v3_small(weights=weights).features
        self.project = ConvBlock(576, 128)

        channels = [128, 96, 64, 48, 32, 16]
        self.decoder = nn.ModuleList(
            ConvBlock(channels[i], channels[i + 1])
            for i in range(len(channels) - 1)
        )
        self.head = nn.Conv2d(channels[-1], 3, kernel_size=3, padding=1)
        self.map_height = map_height
        self.map_width = map_width

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = self.encoder(image)
        x = F.interpolate(x, size=(8, 16), mode="bilinear", align_corners=False)
        x = self.project(x)
        for block in self.decoder:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = block(x)
        x = self.head(x)
        if x.shape[-2:] != (self.map_height, self.map_width):
            x = F.interpolate(
                x,
                size=(self.map_height, self.map_width),
                mode="bilinear",
                align_corners=False,
            )
        # Radiance is nonnegative. Softplus keeps predictions valid while
        # allowing gradients near zero; target tensors are in log1p space.
        return F.softplus(x)


def hdr_log_loss(pred_log: torch.Tensor, target_log: torch.Tensor) -> torch.Tensor:
    """Robust HDR loss: log-radiance error plus a small tone-mapped term."""
    log_term = F.smooth_l1_loss(pred_log, target_log, beta=0.1)
    pred_linear = torch.expm1(pred_log.clamp(max=15.0))
    target_linear = torch.expm1(target_log.clamp(max=15.0))
    # Tone-map the linear term so a few bright sun pixels do not dominate.
    pred_tone = pred_linear / (1.0 + pred_linear)
    target_tone = target_linear / (1.0 + target_linear)
    linear_term = F.l1_loss(pred_tone, target_tone)
    return log_term + 0.1 * linear_term
