import torch
from torch import nn
from torchvision.models import efficientnet_b0
from torchvision.transforms.functional import gaussian_blur


class TexturePool(nn.Module):
    """Summarize channel response strength and spatial variation in FP32."""

    def forward(self, x):
        variance, mean = torch.var_mean(x.float(), dim=(-2, -1), correction=0)
        return torch.cat([mean, (variance + 1e-6).sqrt()], dim=1)


class Detector(nn.Module):
    """One logit per RGB image in [0, 1]."""

    def __init__(self, mode="rgb"):
        super().__init__()
        if mode not in ("rgb", "residual", "dual", "compact"):
            raise ValueError(mode)
        width = 0
        self.rgb = self.detail = None
        if mode == "compact":
            # Stop before stride 32. At 224 px the output is 112 x 14 x 14.
            trunk = efficientnet_b0(weights=None).features[:6]
            self.rgb = nn.Sequential(trunk, TexturePool())
            width = 112 * 2
        elif mode != "residual":
            self.rgb = efficientnet_b0(weights=None)
            width = self.rgb.classifier[1].in_features
            self.rgb.classifier = nn.Identity()
        if mode in ("residual", "dual"):
            layers = []
            channels = 3
            for out in (32, 64, 128, 192):
                layers.extend([
                    nn.Conv2d(channels, out, 3, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(out),
                    nn.SiLU(),
                ])
                channels = out
            self.detail = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
            width += channels
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(width, 1))

    def forward(self, x):
        features = []
        if self.rgb is not None:
            features.append(self.rgb(2 * x - 1))
        if self.detail is not None:
            residual = x - gaussian_blur(x, [5, 5], [1.0, 1.0])
            features.append(self.detail(residual * 10))
        return self.head(torch.cat(features, dim=1)).squeeze(1)
