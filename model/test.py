"""
CAHT - Evaluation Script

Computes:
  - Overall accuracy
  - Per-class precision, recall, F1
  - Confusion matrix (saved as PNG)
  - Top-K accuracy

Usage:
    python test.py --data_root ./data --checkpoint ./checkpoints/best.pth
"""

import sys
import argparse
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, str(Path(__file__).parent))
from models.caht import CAHT
from dataset     import get_dataloaders, CLASSES, NUM_CLASSES


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate CAHT")
    p.add_argument("--data_root",   type=str, required=True)
    p.add_argument("--checkpoint",  type=str, required=True)
    p.add_argument("--batch_size",  type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--output_dir",  type=str, default="../results")
    return p.parse_args()


def topk_accuracy(output: torch.Tensor, target: torch.Tensor,
                  k: int = 3) -> float:
    """Returns top-k accuracy as a percentage."""
    with torch.no_grad():
        topk     = output.topk(k, dim=1).indices  # (B, k)
        correct  = topk.eq(target.view(-1, 1).expand_as(topk))
        return 100.0 * correct.any(dim=1).float().mean().item()


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        output = model(images)
        probs  = torch.softmax(output["logits"], dim=1)
        preds  = output["logits"].argmax(dim=1)

        all_preds.append(preds.cpu())
        all_labels.append(labels)
        all_probs.append(probs.cpu())

    return (torch.cat(all_preds).numpy(),
            torch.cat(all_labels).numpy(),
            torch.cat(all_probs).numpy())


def plot_confusion_matrix(cm, class_names, save_path: Path):
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        linewidths=0.5, ax=ax,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True",      fontsize=12)
    ax.set_title("CAHT — Confusion Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Confusion matrix saved: {save_path}")


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── load checkpoint ────────────────────────────────────────────
    ckpt = torch.load(args.checkpoint, map_location=device)
    saved_args = ckpt.get("args", {})

    model = CAHT(
        num_classes = NUM_CLASSES,
        embed_dim   = saved_args.get("embed_dim", 128),
        num_heads   = saved_args.get("num_heads",   4),
        depth       = saved_args.get("depth",       4),
        dropout     = saved_args.get("dropout",   0.1),
    ).to(device)

    model.load_state_dict(ckpt["model"])
    print(f"\nLoaded checkpoint (epoch {ckpt['epoch']}, "
          f"saved best acc: {ckpt.get('best_acc', 0):.2f}%)\n")

    # ── dataloader ─────────────────────────────────────────────────
    _, val_loader = get_dataloaders(
        args.data_root, args.batch_size, args.num_workers, use_sampler=False
    )

    # ── inference ─────────────────────────────────────────────────
    preds, labels, probs = collect_predictions(model, val_loader, device)

    # ── metrics ───────────────────────────────────────────────────
    acc_top1 = 100.0 * (preds == labels).mean()
    print(f"{'─'*50}")
    print(f"  Top-1 Accuracy : {acc_top1:.2f}%")

    # Top-3 accuracy from stored probs
    top3 = np.argsort(probs, axis=1)[:, -3:]
    acc_top3 = 100.0 * np.any(top3 == labels.reshape(-1, 1), axis=1).mean()
    print(f"  Top-3 Accuracy : {acc_top3:.2f}%")
    print(f"{'─'*50}\n")

    # Classification report
    report = classification_report(labels, preds, target_names=CLASSES, digits=4)
    print(report)

    # Save report
    with open(output_dir / "classification_report.txt", "w") as f:
        f.write(f"Top-1 Accuracy: {acc_top1:.2f}%\n")
        f.write(f"Top-3 Accuracy: {acc_top3:.2f}%\n\n")
        f.write(report)

    # ── confusion matrix ──────────────────────────────────────────
    cm = confusion_matrix(labels, preds)
    plot_confusion_matrix(cm, CLASSES, output_dir / "confusion_matrix.png")

    print(f"\nAll results saved to: {output_dir}")


if __name__ == "__main__":
    main()