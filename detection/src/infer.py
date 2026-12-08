"""Inference pipeline for detecting traffic signs on new images or directories."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image

from src.config import CATEGORY_NAMES, IMAGENET_MEAN, IMAGENET_STD
from src.metrics import decode_centernet_predictions
from src.train import load_trained_detector, resolve_device
from src.visualize import draw_detections_on_image


class TrafficSignPredictor:
    """High-level inference wrapper around a saved `TrafficSignCenterNet` checkpoint."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str = "auto",
        conf_threshold: float = 0.30,
        nms_iou_threshold: float = 0.50,
    ) -> None:
        self.device = resolve_device(device)
        self.model, self.ckpt = load_trained_detector(checkpoint_path, device=self.device)
        cfg = self.ckpt.get("config", {})

        self.in_w = int(cfg.get("input_width", 816))
        self.in_h = int(cfg.get("input_height", 480))
        self.down_stride = int(cfg.get("down_stride", 4))
        self.max_detections = int(cfg.get("max_detections", 50))
        self.conf_threshold = conf_threshold
        self.nms_iou_threshold = nms_iou_threshold

        self.mean = np.array(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
        self.std = np.array(IMAGENET_STD, dtype=np.float32)[:, None, None]

    @torch.no_grad()
    def predict_image(self, image_path: str | Path) -> Dict[str, Any]:
        """Detect traffic signs in a single image file and return boxes, labels, and scores."""
        img = Image.open(image_path).convert("RGB")
        orig_w, orig_h = img.size

        resized = img.resize((self.in_w, self.in_h), Image.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
        arr = (arr - self.mean) / self.std
        tensor = torch.from_numpy(arr).unsqueeze(0).to(self.device)

        outputs = self.model(tensor)
        decoded = decode_centernet_predictions(
            outputs,
            orig_sizes=[(orig_w, orig_h)],
            input_size=(self.in_w, self.in_h),
            down_stride=self.down_stride,
            topk=self.max_detections,
            conf_threshold=self.conf_threshold,
            nms_iou_threshold=self.nms_iou_threshold,
        )[0]

        detections: List[Dict[str, Any]] = []
        for box, cls_id, score in zip(decoded["boxes"], decoded["labels"], decoded["scores"]):
            detections.append(
                {
                    "bbox_xyxy": [round(float(v), 2) for v in box],
                    "class_id": int(cls_id),
                    "class_label": CATEGORY_NAMES[int(cls_id)],
                    "confidence": round(float(score), 4),
                }
            )

        return {
            "image_path": str(Path(image_path).resolve()),
            "image_size": [orig_w, orig_h],
            "num_detections": len(detections),
            "detections": detections,
            "_raw": decoded,
        }


def run_inference_cli(
    checkpoint_path: Path,
    input_path: Path,
    output_dir: Path,
    conf_threshold: float = 0.30,
    nms_iou_threshold: float = 0.50,
    device: str = "auto",
) -> List[Dict[str, Any]]:
    """Run inference on a single image or a directory of images and save JSON + visualizations."""
    predictor = TrafficSignPredictor(
        checkpoint_path=checkpoint_path,
        device=device,
        conf_threshold=conf_threshold,
        nms_iou_threshold=nms_iou_threshold,
    )

    exts = {".ppm", ".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    if input_path.is_dir():
        image_files = sorted(p for p in input_path.iterdir() if p.suffix.lower() in exts)
    elif input_path.is_file():
        image_files = [input_path]
    else:
        raise FileNotFoundError(f"Input image or directory not found: {input_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    all_results: List[Dict[str, Any]] = []

    for img_path in image_files:
        res = predictor.predict_image(img_path)
        raw = res.pop("_raw")
        all_results.append(res)

        vis_path = output_dir / f"pred_{img_path.stem}.png"
        draw_detections_on_image(
            image_path=img_path,
            pred_boxes=raw["boxes"],
            pred_labels=raw["labels"],
            pred_scores=raw["scores"],
            save_path=vis_path,
            title=f"Inference: {img_path.name} ({res['num_detections']} sign(s) detected)",
        )

    json_out = output_dir / "predictions.json"
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print(json.dumps(all_results, indent=2))
    print(f"[Infer] Saved visualizations and {json_out}")
    return all_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect traffic signs in images using trained weights.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/best_detector.pt"),
        help="Path to trained .pt model checkpoint",
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to an image (.ppm/.jpg/.png) or directory of images",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/inference"),
        help="Output folder for annotated images and predictions.json",
    )
    parser.add_argument("--conf-threshold", type=float, default=0.30, help="Confidence threshold")
    parser.add_argument("--nms-iou", type=float, default=0.50, help="NMS IoU threshold")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_inference_cli(
        checkpoint_path=args.checkpoint,
        input_path=args.input,
        output_dir=args.output_dir,
        conf_threshold=args.conf_threshold,
        nms_iou_threshold=args.nms_iou,
        device=args.device,
    )
