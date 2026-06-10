"""
CAHT - Context-Aware Hybrid Transformer
Main Model

Assembles all sub-modules into the complete CAHT pipeline:

  Input Image (B, 3, 224, 224)
       │
  CNNBlock               → local feature extraction (B, D, 14, 14)
       │
  HybridAttention        → local + global context fusion (B, D, 14, 14)
       │
  Tokenise               → flatten spatial dims (B, 196, D)
       │
  TransformerEncoder     → global relational reasoning (B, 196, D)
       │
  Pool + ClassHead       → classification (B, num_classes)
"""

import torch
import torch.nn as nn

from .cnn_block         import CNNBlock
from .hybrid_attention  import HybridAttention
from .transformer_block import TransformerEncoder


class ClassificationHead(nn.Module):
    """
    Maps the aggregated token representation to class logits.

    Uses mean-pooling over all tokens (more stable than CLS-token only)
    followed by two linear layers with dropout regularisation.
    """

    def __init__(self, embed_dim: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(embed_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Mean-pooled token (B, D)
        Returns:
            logits (B, num_classes)
        """
        return self.head(x)


class CAHT(nn.Module):
    """
    Context-Aware Hybrid Transformer.

    Args:
        num_classes  : Number of output classes (6 for Intel dataset).
        embed_dim    : Shared embedding dimensionality throughout the model.
        num_heads    : Number of attention heads in the Transformer.
        depth        : Number of Transformer encoder layers.
        dropout      : Dropout probability used in Transformer and classifier.
        in_channels  : Input image channels (default 3 for RGB).

    Model size (default config, ~4.8M parameters):
        embed_dim=128, num_heads=4, depth=4
    """

    def __init__(
        self,
        num_classes: int  = 6,
        embed_dim:   int  = 128,
        num_heads:   int  = 4,
        depth:       int  = 4,
        dropout:     float = 0.1,
        in_channels: int  = 3,
    ):
        super().__init__()
        self.embed_dim = embed_dim

        # 1. CNN: extract spatial feature map (B, D, 14, 14)
        self.cnn = CNNBlock(in_channels=in_channels, embed_dim=embed_dim)

        # 2. Hybrid Attention: enrich features with local + global context
        self.hybrid_attn = HybridAttention(channels=embed_dim)

        # 3. Transformer: model global token interactions
        #    14 * 14 = 196 spatial tokens
        self.transformer = TransformerEncoder(
            embed_dim  = embed_dim,
            num_heads  = num_heads,
            depth      = depth,
            dropout    = dropout,
            num_tokens = 196,
        )

        # 4. Classification head
        self.classifier = ClassificationHead(embed_dim, num_classes, dropout)

        self._init_classifier()

    def _init_classifier(self):
        """Zero-init final linear layer for stable early training."""
        final_linear = self.classifier.head[-1]
        nn.init.zeros_(final_linear.weight)
        nn.init.zeros_(final_linear.bias)

    def tokenise(self, x: torch.Tensor) -> torch.Tensor:
        """
        Flatten spatial CNN feature map into a sequence of tokens.

        Args:
            x: (B, D, H, W)  e.g. (B, 128, 14, 14)
        Returns:
            tokens: (B, H*W, D)  e.g. (B, 196, 128)
        """
        B, D, H, W = x.shape
        return x.flatten(2).transpose(1, 2)   # (B, HW, D)

    def forward(self, x: torch.Tensor) -> dict:
        """
        Full forward pass.

        Args:
            x: Input images (B, 3, 224, 224)

        Returns:
            Dictionary containing:
              'logits'     : Raw class scores (B, num_classes)
              'attn_maps'  : List of attention maps per Transformer layer
              'cnn_feats'  : CNN feature map before attention (for Grad-CAM)
              'hybrid_feats: Feature map after hybrid attention
        """
        # CNN feature extraction
        cnn_feats    = self.cnn(x)                       # (B, D, 14, 14)

        # Hybrid attention: context-aware feature enhancement
        hybrid_feats = self.hybrid_attn(cnn_feats)       # (B, D, 14, 14)

        # Tokenise: spatial map → sequence
        tokens       = self.tokenise(hybrid_feats)        # (B, 196, D)

        # Transformer: global relational reasoning
        tokens, attn_maps = self.transformer(tokens)      # (B, 196, D)

        # Aggregate tokens via mean pooling
        pooled       = tokens.mean(dim=1)                 # (B, D)

        # Classification
        logits       = self.classifier(pooled)            # (B, num_classes)

        return {
            "logits"      : logits,
            "attn_maps"   : attn_maps,
            "cnn_feats"   : cnn_feats,
            "hybrid_feats": hybrid_feats,
        }

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Convenience method: returns class indices (no gradients)."""
        with torch.no_grad():
            output = self.forward(x)
            return output["logits"].argmax(dim=1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)