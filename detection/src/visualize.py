"""Visualization utilities for bounding boxes, class labels, confidence scores, and training curves."""

import os
import sys
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-gtsdb")

import matplotlib
if "ipykernel" not in sys.modules and "google.colab" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.config import CATEGORY_COLORS, CATEGORY_NAMES


def draw_detections_on_image(
    image_path: str | Path,
    pred_boxes: np.ndarray,
    pred_labels: np.ndarray,
    pred_scores: np.ndarray,
    save_path: str | Path,
    gt_boxes: np.ndarray | None = None,
    gt_labels: np.ndarray | None = None,
    title: str | None = None,
) -> None:
    """Render predicted boxes (solid colored) and optional ground-truth boxes (dashed lime)."""
    img = Image.open(image_path).convert("RGB")
    width, height = img.size

    fig, ax = plt.subplots(1, 1, figsize=(13.6, 8.0), dpi=100)
    ax.imshow(img)
    ax.set_axis_off()

    # Optional Ground Truth overlay (dashed green border)
    if gt_boxes is not None and gt_labels is not None:
        for box, cls_id in zip(gt_boxes, gt_labels):
            x1, y1, x2, y2 = box
            rect = patches.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                linewidth=1.6,
                edgecolor="#06D6A0",
                facecolor="none",
                linestyle="--",
            )
            ax.add_patch(rect)

    # Predicted detections (solid class-colored border + label pill)
    for box, cls_id, score in zip(pred_boxes, pred_labels, pred_scores):
        x1, y1, x2, y2 = box
        cls_int = int(cls_id)
        color = CATEGORY_COLORS.get(cls_int, "#E63946")
        label_text = f"{CATEGORY_NAMES[cls_int]} {score:.2f}"

        rect = patches.Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=2.2,
            edgecolor=color,
            facecolor="none",
        )
        ax.add_patch(rect)

        text_y = max(16.0, y1 - 6.0)
        ax.text(
            x1,
            text_y,
            label_text,
            fontsize=9.5,
            fontweight="bold",
            color="white",
            bbox=dict(boxstyle="round,pad=0.2", facecolor=color, edgecolor="none", alpha=0.88),
        )

    if title:
        ax.set_title(title, fontsize=12, fontweight="bold", pad=8)

    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.2)
    fig.savefig(save_path, bbox_inches="tight", dpi=110)
    plt.close(fig)


def plot_training_history(history: List[Dict[str, Any]], save_path: str | Path) -> None:
    """Save a two-panel plot of training losses and validation detection metrics over epochs."""
    if not history:
        return

    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    map50 = [h["mAP@0.5"] for h in history]
    map50_95 = [h["mAP@0.5:0.95"] for h in history]
    prec = [h["precision"] for h in history]
    rec = [h["recall"] for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=120)

    ax1.plot(epochs, train_loss, label="Train Total Loss", linewidth=2.0, color="#1D3557")
    ax1.plot(epochs, val_loss, label="Val Total Loss", linewidth=2.0, color="#E63946")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("CenterNet Multi-Task Loss")
    ax1.set_title("Training & Validation Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, map50, label="mAP@0.5", linewidth=2.2, color="#2A9D8F")
    ax2.plot(epochs, map50_95, label="mAP@0.5:0.95", linewidth=2.2, color="#1D70B8")
    ax2.plot(epochs, prec, label="Precision (IoU=0.5)", linewidth=1.6, linestyle="--", color="#F4A261")
    ax2.plot(epochs, rec, label="Recall (IoU=0.5)", linewidth=1.6, linestyle=":", color="#E76F51")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.set_ylim(0.0, 1.02)
    ax2.set_title("Validation Detection Metrics (GTSDB)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
