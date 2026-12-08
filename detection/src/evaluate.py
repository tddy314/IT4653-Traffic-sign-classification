"""Standalone evaluation & visualization CLI for a saved TrafficSignCenterNet checkpoint."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

from src.colab_utils import ensure_gtsdb_data
from src.config import DetectorConfig, is_colab_env
from src.dataset import build_dataloaders
from src.loss import CenterNetCriterion
from src.preprocess import prepare_gtsdb_manifests
from src.train import load_trained_detector, resolve_device, run_validation
from src.visualize import draw_detections_on_image


def evaluate_checkpoint(
    checkpoint_path: Path,
    device_str: str = "auto",
    conf_threshold: float = 0.30,
    num_vis_samples: int = 12,
    raw_data_dir: Optional[Path] = None,
    processed_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    auto_download: Optional[bool] = None,
) -> Dict[str, Any]:
    """Reload trained weights, compute full COCO/GTSDB metrics, and render validation detections."""
    device = resolve_device(device_str)
    model, ckpt = load_trained_detector(checkpoint_path, device=device)
    saved_cfg = ckpt.get("config", {})

    cfg = DetectorConfig(
        input_width=int(saved_cfg.get("input_width", 816)),
        input_height=int(saved_cfg.get("input_height", 480)),
        down_stride=int(saved_cfg.get("down_stride", 4)),
        num_classes=int(saved_cfg.get("num_classes", 4)),
        fpn_channels=int(saved_cfg.get("fpn_channels", 64)),
        head_channels=int(saved_cfg.get("head_channels", 64)),
        conf_threshold=conf_threshold,
    )
    if raw_data_dir is not None:
        cfg.raw_data_dir = Path(raw_data_dir)
    if processed_dir is not None:
        cfg.processed_dir = Path(processed_dir)
    if output_dir is not None:
        cfg.output_dir = Path(output_dir)

    should_download = is_colab_env() if auto_download is None else auto_download
    cfg.raw_data_dir = ensure_gtsdb_data(cfg.raw_data_dir, auto_download=should_download)
    if not (cfg.processed_dir / "train.json").exists() or not (cfg.processed_dir / "val.json").exists():
        prepare_gtsdb_manifests(cfg, auto_download=should_download)

    _, val_loader = build_dataloaders(cfg, pin_memory=(device.type == "cuda"))
    criterion = CenterNetCriterion(
        hm_weight=cfg.hm_weight,
        wh_weight=cfg.wh_weight,
        off_weight=cfg.off_weight,
    )

    val_losses, metrics, sample_records = run_validation(
        model,
        val_loader,
        criterion,
        cfg,
        device,
        op_conf_threshold=conf_threshold,
    )

    report = {
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_epoch": int(ckpt.get("epoch", -1)),
        "val_losses": {k: round(v, 4) for k, v in val_losses.items()},
        "metrics": metrics,
    }

    out_dir = cfg.output_dir / "eval"
    vis_dir = out_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Prioritize visualizing validation scenes that contain multiple or diverse signs
    non_empty = [r for r in sample_records if len(r["gt_boxes"]) > 0]
    non_empty.sort(key=lambda r: (-len(r["gt_boxes"]), r["image_id"]))
    selected = non_empty[:num_vis_samples]

    for rec in selected:
        pred = rec["pred"]
        keep = pred["scores"] >= conf_threshold
        boxes = pred["boxes"][keep]
        labels = pred["labels"][keep]
        scores = pred["scores"][keep]

        save_file = vis_dir / f"val_{rec['image_id']}.png"
        draw_detections_on_image(
            image_path=rec["image_path"],
            pred_boxes=boxes,
            pred_labels=labels,
            pred_scores=scores,
            gt_boxes=rec["gt_boxes"],
            gt_labels=rec["gt_labels"],
            save_path=save_file,
            title=(
                f"GTSDB Val {rec['image_id']}.ppm — "
                f"Preds: {len(boxes)} (solid) | Ground Truth: {len(rec['gt_boxes'])} (dashed green)"
            ),
        )

    print(json.dumps(report, indent=2))
    print(f"[Eval] Saved {len(selected)} annotated validation images to {vis_dir}")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate saved TrafficSignCenterNet on GTSDB val set.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/best_detector.pt"),
        help="Path to trained .pt checkpoint",
    )
    parser.add_argument("--conf-threshold", type=float, default=0.30, help="Confidence threshold")
    parser.add_argument("--num-vis", type=int, default=12, help="Number of validation visualizations")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--raw-data-dir", type=Path, default=None, help="Path to GTSDB .ppm & gt.txt directory")
    parser.add_argument("--processed-dir", type=Path, default=None, help="Path to processed train.json/val.json")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output folder for evaluation report & images")
    parser.add_argument(
        "--auto-download",
        action="store_true",
        help="Automatically download & extract GTSDB TrainIJCNN2013.zip if missing",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        device_str=args.device,
        conf_threshold=args.conf_threshold,
        num_vis_samples=args.num_vis,
        raw_data_dir=args.raw_data_dir,
        processed_dir=args.processed_dir,
        output_dir=args.output_dir,
        auto_download=args.auto_download or is_colab_env(),
    )
