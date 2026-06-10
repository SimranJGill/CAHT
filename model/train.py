"""
CAHT - Training Script

Features:
  - Mixed precision (AMP) for faster training on modern GPUs
  - Cosine annealing LR schedule with linear warmup
  - Label smoothing cross-entropy for better generalisation
  - Gradient clipping to prevent exploding gradients
  - TensorBoard logging
  - Best-model checkpointing
  - Resume from checkpoint

Usage:
    python train.py --data_root ./data --epochs 30 --batch_size 32
"""

import os
import sys
import time
import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter

# ── project imports ────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from models.caht import CAHT
from dataset     import get_dataloaders, NUM_CLASSES


# ─────────────────────────────────────────────
# Argument parser
# ─────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Train CAHT on Intel Image Dataset")
    p.add_argument("--data_root",   type=str,   default="./data",
                   help="Path to dataset root")
    p.add_argument("--epochs",      type=int,   default=30)
    p.add_argument("--batch_size",  type=int,   default=32)
    p.add_argument("--lr",          type=float, default=3e-4,
                   help="Peak learning rate")
    p.add_argument("--warmup",      type=int,   default=3,
                   help="Warmup epochs")
    p.add_argument("--embed_dim",   type=int,   default=128)
    p.add_argument("--num_heads",   type=int,   default=4)
    p.add_argument("--depth",       type=int,   default=4)
    p.add_argument("--dropout",     type=float, default=0.1)
    p.add_argument("--num_workers", type=int,   default=4)
    p.add_argument("--resume",      type=str,   default=None,
                   help="Path to checkpoint to resume from")
    p.add_argument("--save_dir",    type=str,   default="./checkpoints")
    p.add_argument("--log_dir",     type=str,   default="./logs")
    p.add_argument("--amp",         action="store_true", default=True)
    return p.parse_args()


# ─────────────────────────────────────────────
# LR Schedule: linear warmup + cosine decay
# ─────────────────────────────────────────────
def get_scheduler(optimizer, warmup_epochs: int, total_epochs: int,
                  steps_per_epoch: int):
    warmup_steps = warmup_epochs * steps_per_epoch
    total_steps  = total_epochs  * steps_per_epoch

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.14159)).item())

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ─────────────────────────────────────────────
# Training / validation loops
# ─────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, scaler,
                    scheduler, device, epoch, writer):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    start = time.time()

    for step, (images, labels) in enumerate(loader):
        images, labels = images.to(device, non_blocking=True), \
                         labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=scaler.is_enabled()):
            output = model(images)
            loss   = criterion(output["logits"], labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        # metrics
        preds    = output["logits"].argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
        total_loss += loss.item() * labels.size(0)

        global_step = epoch * len(loader) + step
        if writer:
            writer.add_scalar("train/loss_step", loss.item(), global_step)
            writer.add_scalar("train/lr", scheduler.get_last_lr()[0], global_step)

    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    elapsed  = time.time() - start

    print(f"  [Train] Loss: {avg_loss:.4f} | Acc: {accuracy:.2f}% | "
          f"Time: {elapsed:.1f}s")
    return avg_loss, accuracy


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), \
                         labels.to(device, non_blocking=True)

        output = model(images)
        loss   = criterion(output["logits"], labels)

        preds    = output["logits"].argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
        total_loss += loss.item() * labels.size(0)

    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    print(f"  [Val]   Loss: {avg_loss:.4f} | Acc: {accuracy:.2f}%")
    return avg_loss, accuracy


# ─────────────────────────────────────────────
# Main training routine
# ─────────────────────────────────────────────
def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  CAHT Training")
    print(f"  Device    : {device}")
    print(f"  Epochs    : {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  AMP       : {args.amp}")
    print(f"{'='*60}\n")

    # ── directories ──────────────────────────────────────────────
    save_dir = Path(args.save_dir); save_dir.mkdir(parents=True, exist_ok=True)
    log_dir  = Path(args.log_dir);  log_dir.mkdir(parents=True, exist_ok=True)

    # ── data ─────────────────────────────────────────────────────
    train_loader, val_loader = get_dataloaders(
        args.data_root, args.batch_size, args.num_workers
    )

    # ── model ────────────────────────────────────────────────────
    model = CAHT(
        num_classes = NUM_CLASSES,
        embed_dim   = args.embed_dim,
        num_heads   = args.num_heads,
        depth       = args.depth,
        dropout     = args.dropout,
    ).to(device)

    print(f"  Parameters: {model.count_parameters():,}\n")

    # ── loss / optimiser / scaler ─────────────────────────────────
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=1e-2, betas=(0.9, 0.999))
    scaler    = GradScaler(enabled=args.amp and device.type == "cuda")
    scheduler = get_scheduler(optimizer, args.warmup, args.epochs,
                               len(train_loader))

    # ── TensorBoard ───────────────────────────────────────────────
    writer = SummaryWriter(log_dir)

    # ── resume ────────────────────────────────────────────────────
    start_epoch = 0
    best_acc    = 0.0
    history     = {"train_loss": [], "val_loss": [],
                   "train_acc":  [], "val_acc":  []}

    if args.resume and Path(args.resume).exists():
        ckpt        = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        best_acc    = ckpt.get("best_acc", 0.0)
        history     = ckpt.get("history", history)
        print(f"  Resumed from epoch {start_epoch} (best acc: {best_acc:.2f}%)\n")

    # ── training loop ─────────────────────────────────────────────
    for epoch in range(start_epoch, args.epochs):
        print(f"Epoch [{epoch+1}/{args.epochs}]")

        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer,
            scaler, scheduler, device, epoch, writer
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        # TensorBoard epoch-level
        writer.add_scalars("Loss",     {"train": tr_loss,  "val": val_loss},  epoch)
        writer.add_scalars("Accuracy", {"train": tr_acc,   "val": val_acc},   epoch)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(val_acc)

        # ── checkpoint ──
        is_best = val_acc > best_acc
        if is_best:
            best_acc = val_acc
            print(f"  ✓ New best accuracy: {best_acc:.2f}%")

        ckpt = {
            "epoch"     : epoch,
            "model"     : model.state_dict(),
            "optimizer" : optimizer.state_dict(),
            "best_acc"  : best_acc,
            "history"   : history,
            "args"      : vars(args),
        }
        torch.save(ckpt, save_dir / "last.pth")
        if is_best:
            torch.save(ckpt, save_dir / "best.pth")

        print()

    # ── save training history as JSON (for website visualisations) ──
    with open(save_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    writer.close()
    print(f"\nTraining complete. Best Val Accuracy: {best_acc:.2f}%")
    print(f"Checkpoints saved to: {save_dir}")


if __name__ == "__main__":
    main()