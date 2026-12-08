"""Anchor-Free CenterNet-FPN Object Detector built from scratch in PyTorch.

Architecture Overview:
1. Backbone (`ResNet18Backbone`):
   Extracts multi-scale feature maps C2 (stride 4, 64ch), C3 (stride 8, 128ch),
   C4 (stride 16, 256ch), and C5 (stride 32, 512ch). Initialized from ImageNet
   weights to combat overfitting on GTSDB's 600-image dataset.
2. Neck (`LightweightFPN`):
   Top-down Feature Pyramid Network with 1x1 lateral projections and bilinear upsampling
   + 3x3 smoothing convolutions, fusing high-level semantic features (C5..C3) down into
   the high-resolution P2 (stride 4) feature map so small 16px-38px traffic signs have
   both sharp spatial localization and rich semantic context.
3. Decoupled Detection Heads (`CenterNetHeads`):
   - `hm_head`: Predicts `num_classes` center heatmaps (logits -> sigmoid scores in (0, 1)).
     Peaks correspond to object centers, class labels, and confidence scores.
   - `wh_head`: Predicts `(width, height)` in stride-4 grid units at each center.
   - `off_head`: Predicts `(dx, dy)` sub-pixel discretization offset in `[0, 1)`.
"""

import math
import os
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


class ConvBNReLU(nn.Module):
    """Standard 2D convolution + BatchNorm + ReLU block."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResNet18Backbone(nn.Module):
    """Multi-scale feature extractor exposing C2 (s=4), C3 (s=8), C4 (s=16), C5 (s=32)."""

    def __init__(self, pretrained: bool = True, cache_dir: Path | None = None) -> None:
        super().__init__()
        if cache_dir is not None:
            os.environ.setdefault("TORCH_HOME", str(cache_dir))

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        base = resnet18(weights=weights)

        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)  # stride 4
        self.layer1 = base.layer1  # C2: stride 4,  64 ch
        self.layer2 = base.layer2  # C3: stride 8,  128 ch
        self.layer3 = base.layer3  # C4: stride 16, 256 ch
        self.layer4 = base.layer4  # C5: stride 32, 512 ch

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return c2, c3, c4, c5


class LightweightFPN(nn.Module):
    """Top-down Feature Pyramid fusing C5->C4->C3->C2 into a stride-4 P2 feature map."""

    def __init__(
        self,
        in_channels: Tuple[int, int, int, int] = (64, 128, 256, 512),
        out_channels: int = 64,
    ) -> None:
        super().__init__()
        c2_ch, c3_ch, c4_ch, c5_ch = in_channels

        self.lat5 = nn.Conv2d(c5_ch, out_channels, kernel_size=1, bias=False)
        self.lat4 = nn.Conv2d(c4_ch, out_channels, kernel_size=1, bias=False)
        self.lat3 = nn.Conv2d(c3_ch, out_channels, kernel_size=1, bias=False)
        self.lat2 = nn.Conv2d(c2_ch, out_channels, kernel_size=1, bias=False)

        self.smooth4 = ConvBNReLU(out_channels, out_channels, kernel_size=3, padding=1)
        self.smooth3 = ConvBNReLU(out_channels, out_channels, kernel_size=3, padding=1)
        self.smooth2 = ConvBNReLU(out_channels, out_channels, kernel_size=3, padding=1)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(
        self,
        features: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        c2, c3, c4, c5 = features

        p5 = self.lat5(c5)
        p4 = self.smooth4(
            self.lat4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode="bilinear", align_corners=False)
        )
        p3 = self.smooth3(
            self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        )
        p2 = self.smooth2(
            self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        )
        return p2


class CenterNetHeads(nn.Module):
    """Decoupled CenterNet prediction branches for heatmap, box size (w, h), and offset (dx, dy)."""

    def __init__(self, in_channels: int, head_channels: int, num_classes: int) -> None:
        super().__init__()
        # Center heatmap head (prior probability p=0.01 -> bias = -log((1-p)/p) = -2.19)
        self.hm_stem = ConvBNReLU(in_channels, head_channels, kernel_size=3, padding=1)
        self.hm_out = nn.Conv2d(head_channels, num_classes, kernel_size=1, bias=True)

        # Box width & height regression head
        self.wh_stem = ConvBNReLU(in_channels, head_channels, kernel_size=3, padding=1)
        self.wh_out = nn.Conv2d(head_channels, 2, kernel_size=1, bias=True)

        # Sub-pixel center offset regression head
        self.off_stem = ConvBNReLU(in_channels, head_channels, kernel_size=3, padding=1)
        self.off_out = nn.Conv2d(head_channels, 2, kernel_size=1, bias=True)

        self._init_weights()

    def _init_weights(self) -> None:
        for stem in (self.hm_stem, self.wh_stem, self.off_stem):
            for m in stem.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.normal_(m.weight, std=0.01)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)

        # Focal-loss stability prior for sparse positive centers
        prior_prob = 0.01
        bias_value = -math.log((1.0 - prior_prob) / prior_prob)
        nn.init.normal_(self.hm_out.weight, std=0.01)
        nn.init.constant_(self.hm_out.bias, bias_value)

        for reg_out in (self.wh_out, self.off_out):
            nn.init.normal_(reg_out.weight, std=0.001)
            nn.init.zeros_(reg_out.bias)

    def forward(self, feat: torch.Tensor) -> Dict[str, torch.Tensor]:
        hm_logits = self.hm_out(self.hm_stem(feat))
        # ReLU guarantees non-negative predicted box width/height
        wh = F.relu(self.wh_out(self.wh_stem(feat)))
        off = self.off_out(self.off_stem(feat))
        return {
            "hm_logits": hm_logits,
            "wh": wh,
            "off": off,
        }


class TrafficSignCenterNet(nn.Module):
    """Complete Single-Stage Anchor-Free Traffic Sign Detector."""

    def __init__(
        self,
        num_classes: int = 4,
        fpn_channels: int = 64,
        head_channels: int = 64,
        pretrained_backbone: bool = True,
        cache_dir: Path | None = None,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.backbone = ResNet18Backbone(pretrained=pretrained_backbone, cache_dir=cache_dir)
        self.neck = LightweightFPN(in_channels=(64, 128, 256, 512), out_channels=fpn_channels)
        self.heads = CenterNetHeads(
            in_channels=fpn_channels,
            head_channels=head_channels,
            num_classes=num_classes,
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        pyramid_feats = self.backbone(x)
        p2 = self.neck(pyramid_feats)
        return self.heads(p2)
