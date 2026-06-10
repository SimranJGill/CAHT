"""
CAHT - Context-Aware Hybrid Transformer
Transformer Encoder Block

Processes the tokenised CNN feature maps using multi-head self-attention
to capture global relationships between image patches.

Design choices:
- Pre-LN (layer norm before attention) for more stable training
- Learned positional embeddings (more flexible than sinusoidal)
- GELU activation in FFN (standard for vision transformers)
- Dropout for regularisation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadSelfAttention(nn.Module):
    """
    Standard multi-head self-attention.

    Each head attends to different aspects of the token sequence,
    enabling the model to capture diverse relational patterns.
    """

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert embed_dim % num_heads == 0, \
            f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"

        self.embed_dim  = embed_dim
        self.num_heads  = num_heads
        self.head_dim   = embed_dim // num_heads
        self.scale      = math.sqrt(self.head_dim)

        self.qkv_proj   = nn.Linear(embed_dim, embed_dim * 3, bias=False)
        self.out_proj   = nn.Linear(embed_dim, embed_dim)
        self.attn_drop  = nn.Dropout(dropout)
        self.proj_drop  = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Token sequence (B, N, D)
        Returns:
            out: Attended output (B, N, D)
            attn_weights: Attention matrix (B, H, N, N) — saved for visualisation
        """
        B, N, D = x.shape
        H = self.num_heads

        # Project to Q, K, V in one matrix multiply then split
        qkv = self.qkv_proj(x)                           # (B, N, 3D)
        qkv = qkv.reshape(B, N, 3, H, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)                # (3, B, H, N, head_dim)
        q, k, v = qkv.unbind(dim=0)                      # each: (B, H, N, head_dim)

        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) / self.scale   # (B, H, N, N)
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v)                                  # (B, H, N, head_dim)
        out = out.transpose(1, 2).reshape(B, N, D)        # (B, N, D)
        out = self.proj_drop(self.out_proj(out))

        return out, attn.detach()


class FeedForward(nn.Module):
    """
    Position-wise FFN: expand → GELU → contract.
    The expansion factor of 4× is standard in vision transformers.
    """

    def __init__(self, embed_dim: int, ff_dim: int = None, dropout: float = 0.1):
        super().__init__()
        ff_dim = ff_dim or embed_dim * 4
        self.net = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """
    Single Transformer encoder layer (Pre-LN formulation).

    Pre-LN applies layer normalisation before each sub-layer,
    which stabilises gradients during early training.

    z  = x + MHSA( LN(x) )
    y  = z + FFN(  LN(z) )
    """

    def __init__(self, embed_dim: int, num_heads: int,
                 ff_dim: int = None, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.attn  = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.ffn   = FeedForward(embed_dim, ff_dim, dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, N, D)
        Returns:
            x: Updated token sequence (B, N, D)
            attn: Attention weights for visualisation (B, H, N, N)
        """
        attn_out, attn_weights = self.attn(self.norm1(x))
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, attn_weights


class TransformerEncoder(nn.Module):
    """
    Stack of Transformer blocks with learnable positional embeddings.

    Positional embeddings are critical: they give the model knowledge
    of spatial token positions, which pure attention cannot infer.
    """

    def __init__(self, embed_dim: int = 128, num_heads: int = 4,
                 depth: int = 4, ff_dim: int = None,
                 dropout: float = 0.1, num_tokens: int = 196):
        super().__init__()
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_tokens, embed_dim)
        )
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.pos_drop = nn.Dropout(dropout)
        self.layers   = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, ff_dim, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list]:
        """
        Args:
            x: Token sequence (B, N, D)  — N = 196 for 14×14 feature maps
        Returns:
            x:     Encoded tokens (B, N, D)
            attns: List of attention maps from each layer
        """
        x = self.pos_drop(x + self.pos_embed)

        attn_maps = []
        for layer in self.layers:
            x, attn = layer(x)
            attn_maps.append(attn)

        x = self.norm(x)
        return x, attn_maps