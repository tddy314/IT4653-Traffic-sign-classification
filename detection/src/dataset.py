"""PyTorch Dataset, traffic-sign-safe augmentations, and CenterNet target encoding.

Why no horizontal flip?
In traffic sign detection, horizontal flipping alters semantics (e.g., 'keep right' vs
'keep left', 'bend right' vs 'bend left', asymmetric digits on speed limits). Even under
coarse 4-category labels, avoiding horizontal flip preserves natural sign appearance and
roadside geometry. Instead, we apply photometric jitter and random scale-crop jitter.
"""

import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset

from src.config import IMAGENET_MEAN, IMAGENET_STD, DetectorConfig


def gaussian_radius(det_size: Tuple[float, float], min_overlap: float = 0.7) -> int:
    """Compute adaptive 2D Gaussian radius (CornerNet / CenterNet formulation)
    so any shifted box inside the radius maintains >= `min_overlap` IoU with GT.
    """
    height, width = det_size
    if height <= 0 or width <= 0:
        return 1

    a1 = 1.0
    b1 = height + width
    c1 = width * height * (1.0 - min_overlap) / (1.0 + min_overlap)
    sq1 = math.sqrt(max(0.0, b1**2 - 4.0 * a1 * c1))
    r1 = (b1 + sq1) / 2.0

    a2 = 4.0
    b2 = 2.0 * (height + width)
    c2 = (1.0 - min_overlap) * width * height
    sq2 = math.sqrt(max(0.0, b2**2 - 4.0 * a2 * c2))
    r2 = (b2 + sq2) / 2.0

    a3 = 4.0 * min_overlap
    b3 = -2.0 * min_overlap * (height + width)
    c3 = (min_overlap - 1.0) * width * height
    sq3 = math.sqrt(max(0.0, b3**2 - 4.0 * a3 * c3))
    r3 = (b3 + sq3) / 2.0

    return max(1, int(min(r1, r2, r3)))


def draw_umich_gaussian(heatmap: np.ndarray, center: Tuple[int, int], radius: int) -> None:
    """Draw a 2D Gaussian peak (max=1.0) onto a single-channel heatmap in-place."""
    diameter = 2 * radius + 1
    sigma = diameter / 6.0
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    gaussian = np.exp(-(x * x + y * y) / (2.0 * sigma * sigma)).astype(np.float32)
    gaussian[gaussian < np.finfo(gaussian.dtype).eps * gaussian.max()] = 0.0

    cx, cy = center
    height, width = heatmap.shape[0], heatmap.shape[1]

    left, right = min(cx, radius), min(width - cx, radius + 1)
    top, bottom = min(cy, radius), min(height - cy, radius + 1)

    if left + right <= 0 or top + bottom <= 0:
        return

    masked_heatmap = heatmap[cy - top : cy + bottom, cx - left : cx + right]
    masked_gaussian = gaussian[radius - top : radius + bottom, radius - left : radius + right]
    np.maximum(masked_heatmap, masked_gaussian, out=masked_heatmap)


def apply_photometric_jitter(img: Image.Image) -> Image.Image:
    """Mild brightness, contrast, and color saturation jitter for outdoor lighting variation."""
    if random.random() < 0.7:
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.80, 1.20))
    if random.random() < 0.7:
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.80, 1.20))
    if random.random() < 0.5:
        img = ImageEnhance.Color(img).enhance(random.uniform(0.85, 1.15))
    return img


def apply_random_scale_crop(
    img: Image.Image,
    boxes: np.ndarray,
    labels: np.ndarray,
    scale_range: Tuple[float, float] = (0.80, 1.15),
) -> Tuple[Image.Image, np.ndarray, np.ndarray]:
    """Random zoom-in / zoom-out with padding/cropping while keeping bounding boxes valid."""
    orig_w, orig_h = img.size
    scale = random.uniform(*scale_range)
    scaled_w = int(round(orig_w * scale))
    scaled_h = int(round(orig_h * scale))

    resized = img.resize((scaled_w, scaled_h), Image.BILINEAR)

    # Place or crop back onto an (orig_w, orig_h) canvas
    canvas = Image.new("RGB", (orig_w, orig_h), (114, 114, 114))
    if scaled_w >= orig_w:
        src_x = random.randint(0, scaled_w - orig_w)
        dst_x = 0
        copy_w = orig_w
    else:
        src_x = 0
        dst_x = random.randint(0, orig_w - scaled_w)
        copy_w = scaled_w

    if scaled_h >= orig_h:
        src_y = random.randint(0, scaled_h - orig_h)
        dst_y = 0
        copy_h = orig_h
    else:
        src_y = 0
        dst_y = random.randint(0, orig_h - scaled_h)
        copy_h = scaled_h

    crop = resized.crop((src_x, src_y, src_x + copy_w, src_y + copy_h))
    canvas.paste(crop, (dst_x, dst_y))

    if len(boxes) == 0:
        return canvas, boxes, labels

    new_boxes = boxes.copy()
    new_boxes[:, [0, 2]] = new_boxes[:, [0, 2]] * scale - src_x + dst_x
    new_boxes[:, [1, 3]] = new_boxes[:, [1, 3]] * scale - src_y + dst_y

    # Clip to canvas and keep boxes that retain >= 45% of scaled area and >= 8px side
    orig_scaled_w = (boxes[:, 2] - boxes[:, 0]) * scale
    orig_scaled_h = (boxes[:, 3] - boxes[:, 1]) * scale
    orig_scaled_area = np.maximum(orig_scaled_w * orig_scaled_h, 1e-6)

    new_boxes[:, [0, 2]] = np.clip(new_boxes[:, [0, 2]], 0, orig_w)
    new_boxes[:, [1, 3]] = np.clip(new_boxes[:, [1, 3]], 0, orig_h)

    clipped_w = new_boxes[:, 2] - new_boxes[:, 0]
    clipped_h = new_boxes[:, 3] - new_boxes[:, 1]
    keep = (
        (clipped_w >= 8.0)
        & (clipped_h >= 8.0)
        & ((clipped_w * clipped_h) / orig_scaled_area >= 0.45)
    )
    return canvas, new_boxes[keep], labels[keep]


class GTSDBDetectionDataset(Dataset):
    """Loads GTSDB scene images and builds CenterNet training/evaluation targets."""

    def __init__(
        self,
        manifest_path: Path,
        cfg: DetectorConfig,
        is_train: bool = True,
    ) -> None:
        super().__init__()
        with open(manifest_path, "r", encoding="utf-8") as f:
            self.records: List[Dict[str, Any]] = json.load(f)
        self.cfg = cfg
        self.is_train = is_train

        self.in_w = cfg.input_width
        self.in_h = cfg.input_height
        self.stride = cfg.down_stride
        self.feat_w = self.in_w // self.stride
        self.feat_h = self.in_h // self.stride
        self.max_objs = cfg.max_detections

        self.mean = np.array(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
        self.std = np.array(IMAGENET_STD, dtype=np.float32)[:, None, None]

    def __len__(self) -> int:
        return len(self.records)

    def _resolve_image_path(self, rec: Dict[str, Any]) -> Path:
        """Resolve `.ppm` image path portably across Local, Google Colab `/content`, and Google Drive."""
        file_name = rec.get("file_name")
        if file_name:
            candidate = self.cfg.raw_data_dir / file_name
            if candidate.is_file():
                return candidate
            nested_candidate = self.cfg.raw_data_dir / "TrainIJCNN2013" / file_name
            if nested_candidate.is_file():
                return nested_candidate

        recorded_path = Path(rec["image_path"])
        if recorded_path.is_file():
            return recorded_path

        raise FileNotFoundError(
            f"GTSDB image '{file_name or recorded_path.name}' not found in "
            f"'{self.cfg.raw_data_dir}' or recorded path '{recorded_path}'."
        )

    def __getitem__(self, index: int) -> Dict[str, Any]:
        rec = self.records[index]
        resolved_img_path = self._resolve_image_path(rec)
        img = Image.open(resolved_img_path).convert("RGB")
        orig_w, orig_h = img.size

        if rec["annotations"]:
            boxes = np.array([a["bbox"] for a in rec["annotations"]], dtype=np.float32)
            labels = np.array([a["category_id"] for a in rec["annotations"]], dtype=np.int64)
        else:
            boxes = np.zeros((0, 4), dtype=np.float32)
            labels = np.zeros((0,), dtype=np.int64)

        # Data augmentation during training
        if self.is_train:
            img = apply_photometric_jitter(img)
            if random.random() < 0.65:
                img, boxes, labels = apply_random_scale_crop(img, boxes, labels)

        # Resize image to network resolution (816 x 480 preserves 1360 x 800 aspect ratio)
        img_resized = img.resize((self.in_w, self.in_h), Image.BILINEAR)
        img_np = np.asarray(img_resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
        img_np = (img_np - self.mean) / self.std

        # Scale boxes to network input space for CenterNet target encoding
        scale_x = self.in_w / float(orig_w)
        scale_y = self.in_h / float(orig_h)

        boxes_net = boxes.copy()
        if len(boxes_net) > 0:
            boxes_net[:, [0, 2]] *= scale_x
            boxes_net[:, [1, 3]] *= scale_y

        # Build CenterNet dense & sparse targets on (feat_h, feat_w) grid
        heatmap = np.zeros((self.cfg.num_classes, self.feat_h, self.feat_w), dtype=np.float32)
        wh_target = np.zeros((self.max_objs, 2), dtype=np.float32)
        off_target = np.zeros((self.max_objs, 2), dtype=np.float32)
        ind_target = np.zeros((self.max_objs,), dtype=np.int64)
        reg_mask = np.zeros((self.max_objs,), dtype=np.float32)

        # Sort by area descending so larger objects don't overwrite smaller object centers
        if len(boxes_net) > 0:
            areas = (boxes_net[:, 2] - boxes_net[:, 0]) * (boxes_net[:, 3] - boxes_net[:, 1])
            order = np.argsort(-areas)
            boxes_net = boxes_net[order]
            labels_ordered = labels[order]
        else:
            labels_ordered = labels

        num_valid = min(len(boxes_net), self.max_objs)
        used_indices = set()
        slot = 0

        for k in range(num_valid):
            x1, y1, x2, y2 = boxes_net[k] / float(self.stride)
            cls_id = int(labels_ordered[k])
            bw = x2 - x1
            bh = y2 - y1
            if bw <= 0 or bh <= 0:
                continue

            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            cx_int = int(np.clip(cx, 0, self.feat_w - 1))
            cy_int = int(np.clip(cy, 0, self.feat_h - 1))

            radius = gaussian_radius((math.ceil(bh), math.ceil(bw)))
            draw_umich_gaussian(heatmap[cls_id], (cx_int, cy_int), radius)

            flat_idx = cy_int * self.feat_w + cx_int
            # Avoid duplicate flat index collisions in sparse regression slots
            if flat_idx in used_indices:
                continue
            used_indices.add(flat_idx)

            ind_target[slot] = flat_idx
            wh_target[slot] = [bw, bh]
            off_target[slot] = [cx - cx_int, cy - cy_int]
            reg_mask[slot] = 1.0
            slot += 1

        # For evaluation, keep ground truth boxes in ORIGINAL image coordinates (1360x800)
        gt_boxes_orig = boxes.copy()
        if not self.is_train:
            # When is_train=False, no crop augmentation was applied so `boxes` == raw GT
            pass

        return {
            "image": torch.from_numpy(img_np),
            "heatmap": torch.from_numpy(heatmap),
            "ind": torch.from_numpy(ind_target),
            "wh": torch.from_numpy(wh_target),
            "off": torch.from_numpy(off_target),
            "reg_mask": torch.from_numpy(reg_mask),
            "gt_boxes": torch.from_numpy(gt_boxes_orig),
            "gt_labels": torch.from_numpy(labels),
            "orig_size": (orig_w, orig_h),
            "image_id": rec["image_id"],
            "image_path": str(resolved_img_path),
        }


def detection_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Custom collate function supporting variable numbers of GT boxes per scene."""
    return {
        "image": torch.stack([b["image"] for b in batch], dim=0),
        "heatmap": torch.stack([b["heatmap"] for b in batch], dim=0),
        "ind": torch.stack([b["ind"] for b in batch], dim=0),
        "wh": torch.stack([b["wh"] for b in batch], dim=0),
        "off": torch.stack([b["off"] for b in batch], dim=0),
        "reg_mask": torch.stack([b["reg_mask"] for b in batch], dim=0),
        "gt_boxes": [b["gt_boxes"] for b in batch],
        "gt_labels": [b["gt_labels"] for b in batch],
        "orig_size": [b["orig_size"] for b in batch],
        "image_id": [b["image_id"] for b in batch],
        "image_path": [b["image_path"] for b in batch],
    }


def build_dataloaders(
    cfg: DetectorConfig, pin_memory: bool = False
) -> Tuple[DataLoader, DataLoader]:
    """Create training and validation PyTorch DataLoaders."""
    train_ds = GTSDBDetectionDataset(cfg.processed_dir / "train.json", cfg, is_train=True)
    val_ds = GTSDBDetectionDataset(cfg.processed_dir / "val.json", cfg, is_train=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
        collate_fn=detection_collate_fn,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
        collate_fn=detection_collate_fn,
        drop_last=False,
    )
    return train_loader, val_loader
