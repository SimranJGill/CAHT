"""
CAHT - Context-Aware Hybrid Transformer
CNN Feature Extraction Block

Extracts local spatial features (edges, textures, shapes) from input images.
Outputs a spatially downsampled feature map that feeds into the Hybrid Attention Module.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Module):
    """Fused Conv -> BatchNorm -> ReLU block."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 stride: int = 1, padding: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size,
                      stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualBlock(nn.Module):
    """
    Lightweight residual block to improve gradient flow during training.
    Uses a skip connection when input and output channels match.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = ConvBNReLU(channels, channels)
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.relu(out + residual)
        return out


class CNNBlock(nn.Module):
    """
    CNN Feature Extractor for CAHT.

    Architecture:
        224x224x3
          -> Stage 1: 112x112x32   (stride-2 conv)
          -> Stage 2: 56x56x64     (stride-2 conv)
          -> Stage 3: 28x28x128    (stride-2 conv + residual)
          -> Stage 4: 14x14x embed_dim  (stride-2 conv + residual)

    Output: (B, embed_dim, 14, 14)
    This 14x14 spatial grid becomes 196 tokens for the Transformer.
    """

    def __init__(self, in_channels: int = 3, embed_dim: int = 128):
        super().__init__()
        self.embed_dim = embed_dim

        # Stage 1: coarse edges and colour gradients
        self.stage1 = ConvBNReLU(in_channels, 32, kernel_size=7,
                                  stride=2, padding=3)          # -> 112x112

        # Stage 2: low-level textures
        self.stage2 = nn.Sequential(
            ConvBNReLU(32, 64, stride=2),                        # -> 56x56
            ResidualBlock(64),
        )

        # Stage 3: mid-level shapes
        self.stage3 = nn.Sequential(
            ConvBNReLU(64, 128, stride=2),                       # -> 28x28
            ResidualBlock(128),
            ResidualBlock(128),
        )

        # Stage 4: high-level semantic features
        self.stage4 = nn.Sequential(
            ConvBNReLU(128, embed_dim, stride=2),                # -> 14x14
            ResidualBlock(embed_dim),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input image tensor of shape (B, 3, 224, 224)

        Returns:
            Feature map of shape (B, embed_dim, 14, 14)
        """
        x = self.stage1(x)   # (B, 32,  112, 112)
        x = self.stage2(x)   # (B, 64,   56,  56)
        x = self.stage3(x)   # (B, 128,  28,  28)
        x = self.stage4(x)   # (B, embed_dim, 14, 14)
        return x