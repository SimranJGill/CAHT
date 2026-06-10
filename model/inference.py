"""
CAHT - Inference Script

Run prediction on a single image and optionally visualise:
  - Predicted class + confidence
  - Top-3 predictions
  - Attention map overlay (last Transformer layer)

Usage:
    python inference.py image.jpg --checkpoint ./checkpoints/best.pth
    python inference.py image.jpg --checkpoint ./checkpoints/best.pth --visualise
"""

import sys
import argparse
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from models.caht import CAHT
from dataset     import get_val_transforms, CLASSES, NUM_CLASSES


def parse_args():
    p = argparse.ArgumentParser(description="CAHT single-image inference")
    p.add_argument("image",       type=str, help="Path to input image")
    p.add_argument("--checkpoint",type=str, required=True)
    p.add_argument("--visualise", action="store_true",
                   help="Save attention map visualisation")
    p.add_argument("--output",    type=str, default="prediction.png")
    return p.parse_args()


def load_image(path: str):
    """Load and preprocess a single image, returning tensor and original PIL image."""
    transform = get_val_transforms()
    img_pil   = Image.open(path).convert("RGB")
    tensor    = transform(img_pil).unsqueeze(0)    # (1, 3, 224, 224)
    return tensor, img_pil


def get_attention_map(attn_maps: list, img_size: int = 224) -> np.ndarray:
    """
    Extracts and upsamples the mean attention map from the last Transformer layer.

    Returns:
        Normalised heatmap of shape (img_size, img_size) in range [0, 1].
    """
    # Use last layer attention; average over heads
    last_attn = attn_maps[-1]              # (1, num_heads, 196, 196)
    attn_mean = last_attn.mean(dim=1)      # (1, 196, 196)

    # Mean attention weight per token (how much attention each token receives)
    attn_map  = attn_mean[0].mean(dim=0)   # (196,)
    attn_map  = attn_map.reshape(14, 14).unsqueeze(0).unsqueeze(0)  # (1,1,14,14)

    attn_map = F.interpolate(attn_map, size=(img_size, img_size),
                              mode="bilinear", align_corners=False)
    attn_map = attn_map.squeeze().cpu().numpy()
    attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)
    return attn_map


def visualise_prediction(img_pil, probs, pred_class, attn_map, save_path: str):
    """
    Creates a 3-panel figure:
      [Original] | [Attention Heatmap] | [Top-3 Confidence Bar]
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("CAHT — Context-Aware Hybrid Transformer",
                 fontsize=14, fontweight="bold")

    # Panel 1: original image
    axes[0].imshow(img_pil)
    axes[0].set_title(f"Input Image", fontsize=11)
    axes[0].axis("off")

    # Panel 2: attention overlay
    heatmap = cm.jet(attn_map)[:, :, :3]
    img_arr = np.array(img_pil.resize((224, 224))) / 255.0
    overlay = 0.55 * img_arr + 0.45 * heatmap
    axes[1].imshow(overlay)
    axes[1].set_title("Transformer Attention Map", fontsize=11)
    axes[1].axis("off")

    # Panel 3: top-3 bar chart
    top3_idx   = np.argsort(probs)[::-1][:3]
    top3_names = [CLASSES[i].capitalize() for i in top3_idx]
    top3_vals  = [probs[i] * 100 for i in top3_idx]
    colours    = ["#2563eb" if CLASSES[i] == pred_class else "#93c5fd"
                  for i in top3_idx]

    bars = axes[2].barh(top3_names[::-1], top3_vals[::-1], color=colours[::-1])
    axes[2].set_xlim(0, 100)
    axes[2].set_xlabel("Confidence (%)", fontsize=10)
    axes[2].set_title(f"Prediction: {pred_class.capitalize()}", fontsize=11)
    for bar, val in zip(bars, top3_vals[::-1]):
        axes[2].text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                     f"{val:.1f}%", va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Visualisation saved: {save_path}")


@torch.no_grad()
def predict(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── load model ─────────────────────────────────────────────────
    ckpt       = torch.load(args.checkpoint, map_location=device)
    saved_args = ckpt.get("args", {})

    model = CAHT(
        num_classes = NUM_CLASSES,
        embed_dim   = saved_args.get("embed_dim", 128),
        num_heads   = saved_args.get("num_heads",   4),
        depth       = saved_args.get("depth",       4),
    ).to(device)

    model.load_state_dict(ckpt["model"])
    model.eval()

    # ── preprocess ─────────────────────────────────────────────────
    tensor, img_pil = load_image(args.image)
    tensor = tensor.to(device)

    # ── inference ─────────────────────────────────────────────────
    output     = model(tensor)
    probs      = torch.softmax(output["logits"], dim=1).squeeze().cpu().numpy()
    pred_idx   = probs.argmax()
    pred_class = CLASSES[pred_idx]
    confidence = probs[pred_idx] * 100

    print(f"\n{'─'*40}")
    print(f"  Predicted Class : {pred_class.upper()}")
    print(f"  Confidence      : {confidence:.2f}%")
    print(f"{'─'*40}")
    print("  Top-3 Predictions:")
    for i in np.argsort(probs)[::-1][:3]:
        print(f"    {CLASSES[i]:12s}  {probs[i]*100:.2f}%")
    print(f"{'─'*40}\n")

    # ── optional visualisation ─────────────────────────────────────
    if args.visualise:
        attn_map = get_attention_map(output["attn_maps"])
        visualise_prediction(img_pil, probs, pred_class, attn_map, args.output)

    return pred_class, confidence


if __name__ == "__main__":
    args = parse_args()
    predict(args)