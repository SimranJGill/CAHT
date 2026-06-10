"""
CAHT - Context-Aware Hybrid Transformer
Hybrid Attention Module

Combines:
  - Local Attention: window-based attention for fine-grained spatial relationships
  - Global Attention: channel-wise squeeze-excitation for scene-level context
  - Feature Reweighting: learned fusion of local and global signals
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class LocalAttention(nn.Module):
    """
    Window-based local spatial attention.

    Splits the feature map into non-overlapping local windows and applies
    depthwise convolution + sigmoid gating to model relationships between
    nearby pixels. Efficient alternative to dense spatial attention.
    """

    def __init__(self, channels: int, window_size: int = 7):
        super().__init__()
        self.window_size = window_size

        # Depthwise conv captures local spatial interactions
        self.local_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=window_size,
                      padding=window_size // 2, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
        )
        # Point-wise projection
        self.proj = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W)
        Returns:
            Locally attended feature map (B, C, H, W)
        """
        attn = self.local_conv(x)
        attn = self.proj(attn)
        return x * self.gate(attn)


class GlobalAttention(nn.Module):
    """
    Squeeze-and-Excitation style global channel attention.

    Compresses spatial dimensions to a channel descriptor, then predicts
    per-channel importance weights — effectively asking:
    'Which feature maps matter most for this whole image?'
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid = max(channels // reduction, 4)

        self.squeeze = nn.AdaptiveAvgPool2d(1)           # global average pooling
        self.excite = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W)
        Returns:
            Channel-recalibrated feature map (B, C, H, W)
        """
        B, C, H, W = x.shape
        scale = self.squeeze(x)              # (B, C, 1, 1)
        scale = self.excite(scale)           # (B, C)
        scale = scale.view(B, C, 1, 1)
        return x * scale


class HybridAttention(nn.Module):
    """
    CAHT Hybrid Attention Module.

    Fuses local and global attention streams with a learnable gating
    mechanism. The gate α learns how much local vs global context to
    emphasise per sample.

    Architecture:
        x ──┬── LocalAttention  ──┐
            └── GlobalAttention ──┴── FeatureReweighting ──> output
    """

    def __init__(self, channels: int, window_size: int = 7, reduction: int = 16):
        super().__init__()
        self.local_attn  = LocalAttention(channels, window_size)
        self.global_attn = GlobalAttention(channels, reduction)

        # Learned fusion: channel-wise gate between local and global
        self.fusion_gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.Sigmoid(),
        )
        # Final projection to blend residual
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: CNN feature map (B, C, H, W)
        Returns:
            Context-enhanced feature map (B, C, H, W)
        """
        local_feat  = self.local_attn(x)    # (B, C, H, W)
        global_feat = self.global_attn(x)   # (B, C, H, W)

        # Soft gate: how much of local vs global to use
        concat = torch.cat([local_feat, global_feat], dim=1)  # (B, 2C, H, W)
        gate   = self.fusion_gate(concat)                     # (B, C,  H, W)

        fused = gate * local_feat + (1 - gate) * global_feat  # (B, C, H, W)
        out   = self.out_proj(fused) + x                      # residual shortcut
        return out