"""GTSDB raw annotation inspection, conversion, and stratified train/val splitting.

Inspects raw GTSDB files (`00000.ppm` .. `00599.ppm` and `gt.txt`), deduplicates
identical annotation lines (e.g. `00340.ppm` has duplicate rows in raw `gt.txt`),
validates bounding boxes against actual image dimensions, maps fine-grained
ClassIDs (0..42) to the 4 official GTSDB categories, and exports structured JSON
manifests for training and evaluation.
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image

from src.colab_utils import ensure_gtsdb_data
from src.config import CATEGORY_NAMES, DetectorConfig, fine_class_to_category, is_colab_env


def parse_gtsdb_annotations(raw_data_dir: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Parse raw GTSDB `gt.txt` and verify all `.ppm` scene images.

    Format verified from `data_gtsdb/ReadMe.txt` and `data_gtsdb/gt.txt`:
        `#ImgNo#.ppm;#leftCol#;#topRow#;#rightCol#;#bottomRow#;#ClassID#`
    """
    gt_file = raw_data_dir / "gt.txt"
    if not gt_file.exists():
        raise FileNotFoundError(f"GTSDB ground truth file not found: {gt_file}")

    ppm_files = sorted(raw_data_dir.glob("*.ppm"))
    if not ppm_files:
        raise FileNotFoundError(f"No .ppm scene images found in {raw_data_dir}")

    # Parse and deduplicate exact duplicate lines in gt.txt
    raw_boxes_by_img: Dict[str, List[Tuple[int, int, int, int, int]]] = defaultdict(list)
    seen_entries = set()
    duplicate_count = 0
    total_raw_lines = 0

    with open(gt_file, "r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            total_raw_lines += 1
            parts = line.split(";")
            if len(parts) != 6:
                raise ValueError(f"Malformed line {line_num} in {gt_file}: {line}")

            img_name = parts[0].strip()
            x1, y1, x2, y2, fine_cls = (int(v) for v in parts[1:])
            entry_key = (img_name, x1, y1, x2, y2, fine_cls)
            if entry_key in seen_entries:
                duplicate_count += 1
                continue
            seen_entries.add(entry_key)
            raw_boxes_by_img[img_name].append((x1, y1, x2, y2, fine_cls))

    records: List[Dict[str, Any]] = []
    category_counts: Counter = Counter()
    box_widths: List[float] = []
    box_heights: List[float] = []

    for ppm_path in ppm_files:
        img_name = ppm_path.name
        with Image.open(ppm_path) as img:
            width, height = img.size

        annotations = []
        for x1, y1, x2, y2, fine_cls in raw_boxes_by_img.get(img_name, []):
            # Clamp to valid image bounds and verify positive area
            x1_c = max(0, min(x1, width - 1))
            y1_c = max(0, min(y1, height - 1))
            x2_c = max(x1_c + 1, min(x2, width))
            y2_c = max(y1_c + 1, min(y2, height))

            cat_id = fine_class_to_category(fine_cls)
            category_counts[CATEGORY_NAMES[cat_id]] += 1
            box_widths.append(float(x2_c - x1_c))
            box_heights.append(float(y2_c - y1_c))

            annotations.append(
                {
                    "bbox": [float(x1_c), float(y1_c), float(x2_c), float(y2_c)],
                    "category_id": cat_id,
                    "category_name": CATEGORY_NAMES[cat_id],
                    "fine_class_id": fine_cls,
                }
            )

        records.append(
            {
                "image_id": ppm_path.stem,
                "file_name": img_name,
                "image_path": str(ppm_path.resolve()),
                "width": width,
                "height": height,
                "annotations": annotations,
            }
        )

    stats = {
        "total_images": len(records),
        "images_with_signs": sum(1 for r in records if r["annotations"]),
        "empty_background_images": sum(1 for r in records if not r["annotations"]),
        "raw_gt_lines": total_raw_lines,
        "duplicate_gt_lines_removed": duplicate_count,
        "unique_boxes": sum(len(r["annotations"]) for r in records),
        "category_counts": dict(category_counts),
        "min_box_size_px": [min(box_widths), min(box_heights)] if box_widths else [0, 0],
        "max_box_size_px": [max(box_widths), max(box_heights)] if box_widths else [0, 0],
        "median_box_size_px": [
            sorted(box_widths)[len(box_widths) // 2],
            sorted(box_heights)[len(box_heights) // 2],
        ]
        if box_widths
        else [0, 0],
    }
    return records, stats


def stratified_split_records(
    records: List[Dict[str, Any]], val_ratio: float = 0.20, seed: int = 42
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split scene records into train and val sets stratified by primary sign category.

    Because GTSDB `TrainIJCNN2013` provides 600 labeled scenes, we create a clean,
    leak-free image-level stratified split (default 80% train = 480 images,
    20% val = 120 images) preserving both class distribution and empty-scene ratio.
    """
    rng = random.Random(seed)
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    # Assign each image to its rarest present category (or "background") for balanced stratification
    cat_freq: Counter = Counter()
    for rec in records:
        for ann in rec["annotations"]:
            cat_freq[ann["category_id"]] += 1

    for rec in records:
        if not rec["annotations"]:
            bucket_key = "background"
        else:
            rarest_cat = min(
                (ann["category_id"] for ann in rec["annotations"]),
                key=lambda cid: cat_freq[cid],
            )
            bucket_key = CATEGORY_NAMES[rarest_cat]
        buckets[bucket_key].append(rec)

    train_records: List[Dict[str, Any]] = []
    val_records: List[Dict[str, Any]] = []

    for key in sorted(buckets.keys()):
        group = list(buckets[key])
        rng.shuffle(group)
        n_val = max(1, int(round(len(group) * val_ratio)))
        val_records.extend(group[:n_val])
        train_records.extend(group[n_val:])

    train_records.sort(key=lambda r: r["image_id"])
    val_records.sort(key=lambda r: r["image_id"])
    return train_records, val_records


def prepare_gtsdb_manifests(cfg: DetectorConfig, auto_download: bool | None = None) -> Dict[str, Any]:
    """Run full preprocessing pipeline and save `train.json`, `val.json`, and `dataset_stats.json`."""
    should_download = is_colab_env() if auto_download is None else auto_download
    cfg.raw_data_dir = ensure_gtsdb_data(cfg.raw_data_dir, auto_download=should_download)

    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    records, stats = parse_gtsdb_annotations(cfg.raw_data_dir)
    train_records, val_records = stratified_split_records(
        records, val_ratio=cfg.val_ratio, seed=cfg.seed
    )

    def summarize_split(split_recs: List[Dict[str, Any]]) -> Dict[str, Any]:
        counts = Counter()
        for r in split_recs:
            for a in r["annotations"]:
                counts[a["category_name"]] += 1
        return {
            "num_images": len(split_recs),
            "images_with_signs": sum(1 for r in split_recs if r["annotations"]),
            "empty_images": sum(1 for r in split_recs if not r["annotations"]),
            "num_boxes": sum(len(r["annotations"]) for r in split_recs),
            "category_counts": {name: counts[name] for name in CATEGORY_NAMES},
        }

    stats["train_split"] = summarize_split(train_records)
    stats["val_split"] = summarize_split(val_records)

    train_path = cfg.processed_dir / "train.json"
    val_path = cfg.processed_dir / "val.json"
    stats_path = cfg.processed_dir / "dataset_stats.json"

    with open(train_path, "w", encoding="utf-8") as f:
        json.dump(train_records, f, indent=2)
    with open(val_path, "w", encoding="utf-8") as f:
        json.dump(val_records, f, indent=2)
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess raw GTSDB dataset into train/val JSON manifests.")
    parser.add_argument("--raw-data-dir", type=Path, default=None, help="Directory containing GTSDB .ppm & gt.txt")
    parser.add_argument("--processed-dir", type=Path, default=None, help="Output directory for train.json & val.json")
    parser.add_argument(
        "--auto-download",
        action="store_true",
        help="Automatically download & extract TrainIJCNN2013.zip if missing",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = DetectorConfig()
    if args.raw_data_dir is not None:
        config.raw_data_dir = args.raw_data_dir
    if args.processed_dir is not None:
        config.processed_dir = args.processed_dir
    summary = prepare_gtsdb_manifests(config, auto_download=args.auto_download or is_colab_env())
    print(json.dumps(summary, indent=2))
