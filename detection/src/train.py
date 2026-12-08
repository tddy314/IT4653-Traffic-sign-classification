"""Training, validation, and checkpointing pipeline with automatic CUDA / AMP acceleration."""

import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.colab_utils import ensure_gtsdb_data
from src.config import DetectorConfig, is_colab_env
from src.dataset import build_dataloaders
from src.loss import CenterNetCriterion
from src.metrics import decode_centernet_predictions, evaluate_detections
from src.model import TrafficSignCenterNet
from src.preprocess import prepare_gtsdb_manifests
from src.visualize import plot_training_history


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str = "auto") -> torch.device:
    """Select CUDA GPU automatically when available, with clean fallback to CPU."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        print("[Warning] CUDA requested but torch.cuda.is_available() is False. Falling back to CPU.")
        return torch.device("cpu")
    return torch.device(requested)


def save_checkpoint(
    path: Path,
    model: TrafficSignCenterNet,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, Any],
    cfg: DetectorConfig,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    best_score: float = -1.0,
    best_epoch: int = 0,
) -> None:
    """Persist model weights, optimizer/scheduler state, epoch, metrics, and configuration."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg_dict = {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()}
    payload: Dict[str, Any] = {
        "epoch": epoch,
        "best_score": best_score,
        "best_epoch": best_epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
        "config": cfg_dict,
    }
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    torch.save(payload, path)


def load_trained_detector(
    checkpoint_path: str | Path,
    device: torch.device | str = "auto",
) -> Tuple[TrafficSignCenterNet, Dict[str, Any]]:
    """Reload a saved `TrafficSignCenterNet` checkpoint onto `device` in eval mode."""
    dev = resolve_device(device) if isinstance(device, str) else device
    ckpt = torch.load(checkpoint_path, map_location=dev, weights_only=False)
    saved_cfg = ckpt.get("config", {})

    model = TrafficSignCenterNet(
        num_classes=int(saved_cfg.get("num_classes", 4)),
        fpn_channels=int(saved_cfg.get("fpn_channels", 64)),
        head_channels=int(saved_cfg.get("head_channels", 64)),
        pretrained_backbone=False,
    ).to(dev)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def run_validation(
    model: TrafficSignCenterNet,
    val_loader: DataLoader,
    criterion: CenterNetCriterion,
    cfg: DetectorConfig,
    device: torch.device,
    op_conf_threshold: float = 0.30,
) -> Tuple[Dict[str, float], Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate loss and COCO/GTSDB object detection metrics across validation loader."""
    model.eval()
    loss_accum = {"loss": 0.0, "hm_loss": 0.0, "wh_loss": 0.0, "off_loss": 0.0}
    num_batches = 0

    all_preds: List[Dict[str, np.ndarray]] = []
    all_gts: List[Dict[str, np.ndarray]] = []
    sample_records: List[Dict[str, Any]] = []

    for batch in val_loader:
        images = batch["image"].to(device, non_blocking=True)
        loss_inputs = {
            "heatmap": batch["heatmap"].to(device, non_blocking=True),
            "ind": batch["ind"].to(device, non_blocking=True),
            "wh": batch["wh"].to(device, non_blocking=True),
            "off": batch["off"].to(device, non_blocking=True),
            "reg_mask": batch["reg_mask"].to(device, non_blocking=True),
        }

        outputs = model(images)
        losses = criterion(outputs, loss_inputs)
        for k in loss_accum:
            loss_accum[k] += float(losses[k].item())
        num_batches += 1

        # Decode with low threshold (0.05) so AP curves integrate full precision-recall trade-off
        batch_preds = decode_centernet_predictions(
            outputs,
            orig_sizes=batch["orig_size"],
            input_size=(cfg.input_width, cfg.input_height),
            down_stride=cfg.down_stride,
            topk=cfg.max_detections,
            conf_threshold=0.05,
            nms_iou_threshold=cfg.nms_iou_threshold,
        )

        for i, pred in enumerate(batch_preds):
            gt_boxes = batch["gt_boxes"][i].numpy()
            gt_labels = batch["gt_labels"][i].numpy()
            all_preds.append(pred)
            all_gts.append({"boxes": gt_boxes, "labels": gt_labels})
            sample_records.append(
                {
                    "image_id": batch["image_id"][i],
                    "image_path": batch["image_path"][i],
                    "pred": pred,
                    "gt_boxes": gt_boxes,
                    "gt_labels": gt_labels,
                }
            )

    avg_losses = {k: v / max(num_batches, 1) for k, v in loss_accum.items()}
    det_metrics = evaluate_detections(
        all_preds,
        all_gts,
        num_classes=cfg.num_classes,
        op_conf_threshold=op_conf_threshold,
    )
    return avg_losses, det_metrics, sample_records


def train_detector(
    cfg: DetectorConfig,
    device_str: str = "auto",
    auto_download: Optional[bool] = None,
    resume_from: Optional[Path] = None,
) -> Dict[str, Any]:
    """End-to-end training loop with AdamW, linear warmup + CosineAnnealingLR, and CUDA AMP."""
    set_global_seed(cfg.seed)
    device = resolve_device(device_str)
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.backends.cudnn.benchmark = True
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"[Train] Device: {device} — {gpu_name} ({vram_gb:.1f} GB VRAM, FP16 AMP enabled)")
    else:
        # Avoid spilling across heterogeneous P/E cores when running on hybrid Intel CPUs
        torch.set_num_threads(min(6, torch.get_num_threads()))
        print(f"[Train] Device: {device} (CUDA available: {torch.cuda.is_available()})")

    print(
        f"[Train] Input resolution: {cfg.input_width}x{cfg.input_height} (stride {cfg.down_stride} -> "
        f"grid {cfg.input_width // cfg.down_stride}x{cfg.input_height // cfg.down_stride})"
    )

    # Ensure raw GTSDB dataset exists (auto-downloads on Google Colab if missing)
    should_download = is_colab_env() if auto_download is None else auto_download
    cfg.raw_data_dir = ensure_gtsdb_data(cfg.raw_data_dir, auto_download=should_download)

    # Ensure preprocessed GTSDB manifests exist
    if not (cfg.processed_dir / "train.json").exists() or not (cfg.processed_dir / "val.json").exists():
        print("[Train] Generating GTSDB train/val JSON manifests from raw gt.txt...")
        prepare_gtsdb_manifests(cfg, auto_download=should_download)

    train_loader, val_loader = build_dataloaders(cfg, pin_memory=use_cuda)

    # On Google Colab, keep torchvision cache on fast local VM disk (/root/.cache/torch)
    cache_dir = None if is_colab_env() else (cfg.project_root / ".cache" / "torch")
    model = TrafficSignCenterNet(
        num_classes=cfg.num_classes,
        fpn_channels=cfg.fpn_channels,
        head_channels=cfg.head_channels,
        pretrained_backbone=cfg.pretrained_backbone,
        cache_dir=cache_dir,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"[Train] Model parameters: {total_params:,}")

    criterion = CenterNetCriterion(
        hm_weight=cfg.hm_weight,
        wh_weight=cfg.wh_weight,
        off_weight=cfg.off_weight,
    )

    # Differential learning rate: slightly lower LR on pretrained ResNet18 backbone
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": cfg.lr * 0.5},
            {"params": model.neck.parameters(), "lr": cfg.lr},
            {"params": model.heads.parameters(), "lr": cfg.lr},
        ],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    warmup_epochs = min(3, max(1, cfg.epochs // 10))
    def lr_lambda(epoch_idx: int) -> float:
        if epoch_idx < warmup_epochs:
            return float(epoch_idx + 1) / float(warmup_epochs)
        progress = (epoch_idx - warmup_epochs) / max(1, cfg.epochs - warmup_epochs)
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    history: List[Dict[str, Any]] = []
    best_score = -1.0
    best_epoch = 0
    start_epoch = 1

    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    if resume_from is not None and Path(resume_from).is_file():
        print(f"[Train] Resuming from checkpoint: {resume_from}")
        ckpt = torch.load(resume_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_score = float(ckpt.get("best_score", -1.0))
        best_epoch = int(ckpt.get("best_epoch", ckpt.get("epoch", 0)))
        hist_file = cfg.output_dir / "training_history.json"
        if hist_file.is_file():
            with open(hist_file, "r", encoding="utf-8") as f:
                loaded_hist = json.load(f)
            history = [h for h in loaded_hist if int(h.get("epoch", 0)) < start_epoch]
        print(f"[Train] Resumed at epoch {start_epoch}/{cfg.epochs} (best_epoch={best_epoch})")

    for epoch in range(start_epoch, cfg.epochs + 1):
        t0 = time.time()
        model.train()
        train_loss_accum = {"loss": 0.0, "hm_loss": 0.0, "wh_loss": 0.0, "off_loss": 0.0}
        steps = 0

        for batch in train_loader:
            images = batch["image"].to(device, non_blocking=True)
            loss_inputs = {
                "heatmap": batch["heatmap"].to(device, non_blocking=True),
                "ind": batch["ind"].to(device, non_blocking=True),
                "wh": batch["wh"].to(device, non_blocking=True),
                "off": batch["off"].to(device, non_blocking=True),
                "reg_mask": batch["reg_mask"].to(device, non_blocking=True),
            }

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_cuda):
                outputs = model(images)
                losses = criterion(outputs, loss_inputs)

            scaler.scale(losses["loss"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()

            for k in train_loss_accum:
                train_loss_accum[k] += float(losses[k].item())
            steps += 1

        scheduler.step()
        avg_train = {k: v / max(steps, 1) for k, v in train_loss_accum.items()}

        val_losses, val_metrics, _ = run_validation(
            model,
            val_loader,
            criterion,
            cfg,
            device,
            op_conf_threshold=cfg.conf_threshold,
        )
        elapsed = time.time() - t0

        record = {
            "epoch": epoch,
            "lr": round(float(optimizer.param_groups[-1]["lr"]), 6),
            "train_loss": round(avg_train["loss"], 4),
            "train_hm_loss": round(avg_train["hm_loss"], 4),
            "train_wh_loss": round(avg_train["wh_loss"], 4),
            "train_off_loss": round(avg_train["off_loss"], 4),
            "val_loss": round(val_losses["loss"], 4),
            "precision": val_metrics["precision"],
            "recall": val_metrics["recall"],
            "f1": val_metrics["f1"],
            "mAP@0.5": val_metrics["mAP@0.5"],
            "mAP@0.5:0.95": val_metrics["mAP@0.5:0.95"],
            "time_sec": round(elapsed, 1),
        }
        history.append(record)

        print(
            f"Epoch [{epoch:02d}/{cfg.epochs:02d}] "
            f"train_loss={record['train_loss']:.3f} (hm={record['train_hm_loss']:.3f}, wh={record['train_wh_loss']:.3f}) | "
            f"val_loss={record['val_loss']:.3f} | "
            f"P={record['precision']:.3f} R={record['recall']:.3f} "
            f"mAP@0.5={record['mAP@0.5']:.4f} mAP@0.5:0.95={record['mAP@0.5:0.95']:.4f} "
            f"({elapsed:.1f}s)"
        )

        # Track best checkpoint by mAP@0.5 + 0.5 * mAP@0.5:0.95
        composite_score = val_metrics["mAP@0.5"] + 0.5 * val_metrics["mAP@0.5:0.95"]
        if composite_score > best_score:
            best_score = composite_score
            best_epoch = epoch
            save_checkpoint(
                cfg.checkpoint_dir / "best_detector.pt",
                model,
                optimizer,
                epoch,
                val_metrics,
                cfg,
                scheduler=scheduler,
                best_score=best_score,
                best_epoch=best_epoch,
            )

        # Save latest checkpoint every epoch (including updated best_score/best_epoch for Colab resume)
        save_checkpoint(
            cfg.checkpoint_dir / "last_detector.pt",
            model,
            optimizer,
            epoch,
            val_metrics,
            cfg,
            scheduler=scheduler,
            best_score=best_score,
            best_epoch=best_epoch,
        )

        # Persist history & curves incrementally
        with open(cfg.output_dir / "training_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        plot_training_history(history, cfg.output_dir / "training_curves.png")

    print(f"[Train] Finished! Best checkpoint saved from epoch {best_epoch} at {cfg.checkpoint_dir / 'best_detector.pt'}")
    return {"best_epoch": best_epoch, "history": history}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TrafficSignCenterNet on GTSDB (Google Colab / GPU ready).")
    parser.add_argument("--epochs", type=int, default=45, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=5e-4, help="Base learning rate")
    parser.add_argument("--input-width", type=int, default=816, help="Network input width")
    parser.add_argument("--input-height", type=int, default=480, help="Network input height")
    parser.add_argument("--conf-threshold", type=float, default=0.30, help="Operating confidence threshold")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader worker count")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--no-pretrained", action="store_true", help="Train ResNet-18 from random init")
    parser.add_argument("--raw-data-dir", type=Path, default=None, help="Path to GTSDB .ppm & gt.txt directory")
    parser.add_argument("--processed-dir", type=Path, default=None, help="Path to processed train.json/val.json")
    parser.add_argument("--checkpoint-dir", type=Path, default=None, help="Directory to save model checkpoints")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory to save training curves & logs")
    parser.add_argument("--resume", type=Path, default=None, help="Path to last_detector.pt to resume training")
    parser.add_argument(
        "--auto-download",
        action="store_true",
        help="Automatically download & extract GTSDB TrainIJCNN2013.zip if missing",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = DetectorConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        input_width=args.input_width,
        input_height=args.input_height,
        conf_threshold=args.conf_threshold,
        num_workers=args.num_workers,
        pretrained_backbone=not args.no_pretrained,
    )
    if args.raw_data_dir is not None:
        config.raw_data_dir = args.raw_data_dir
    if args.processed_dir is not None:
        config.processed_dir = args.processed_dir
    if args.checkpoint_dir is not None:
        config.checkpoint_dir = args.checkpoint_dir
    if args.output_dir is not None:
        config.output_dir = args.output_dir

    train_detector(
        config,
        device_str=args.device,
        auto_download=args.auto_download or is_colab_env(),
        resume_from=args.resume,
    )
