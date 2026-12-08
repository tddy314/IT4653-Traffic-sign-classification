"""Central configuration and GTSDB category definitions."""

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Set

# Official public academic archive URL for GTSDB training set (600 .ppm scenes + gt.txt, ~1.05 GiB)
GTSDB_TRAIN_ZIP_URL: str = (
    "https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/TrainIJCNN2013.zip"
)


def is_colab_env() -> bool:
    """Detect whether execution is running inside a Google Colab runtime (notebook or CLI)."""
    return (
        "google.colab" in sys.modules
        or "COLAB_RELEASE_TAG" in os.environ
        or "COLAB_GPU" in os.environ
    )


# Official GTSDB category groupings from ReadMe.txt (43 fine-grained IDs -> 4 categories)
PROHIBITORY_IDS: Set[int] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 15, 16}
DANGER_IDS: Set[int] = {11, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31}
MANDATORY_IDS: Set[int] = {33, 34, 35, 36, 37, 38, 39, 40}
OTHER_IDS: Set[int] = {6, 12, 13, 14, 17, 32, 41, 42}

CATEGORY_NAMES: List[str] = [
    "Prohibitory",
    "Danger",
    "Mandatory",
    "Other",
]

CATEGORY_COLORS: Dict[int, str] = {
    0: "#E63946",  # Prohibitory - red
    1: "#F4A261",  # Danger - orange
    2: "#1D70B8",  # Mandatory - blue
    3: "#2A9D8F",  # Other - teal
}


def fine_class_to_category(fine_class_id: int) -> int:
    """Map GTSDB fine-grained ClassID (0..42) to 4-category index (0..3)."""
    if fine_class_id in PROHIBITORY_IDS:
        return 0
    if fine_class_id in DANGER_IDS:
        return 1
    if fine_class_id in MANDATORY_IDS:
        return 2
    if fine_class_id in OTHER_IDS:
        return 3
    raise ValueError(f"Unknown GTSDB ClassID: {fine_class_id}")


# ImageNet normalization statistics (compatible with pretrained ResNet-18 backbone)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class DetectorConfig:
    """Hyperparameters for preprocessing, model architecture, training, and inference."""

    # Paths
    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    raw_data_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / "data_gtsdb"
    )
    processed_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / "data" / "processed"
    )
    checkpoint_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / "checkpoints"
    )
    output_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / "outputs"
    )

    # Input & feature stride
    # Native GTSDB is 1360 x 800 (aspect ratio 1.70).
    # 816 x 480 is exact 0.6x of 1360 x 800 (preserving the exact 1.70 aspect ratio and divisible by 16).
    # At stride=4, output feature map is 204 x 120 -> smallest 16px sign is 9.6px (2.4 grid cells).
    input_width: int = 816
    input_height: int = 480
    down_stride: int = 4

    # Model
    num_classes: int = 4
    fpn_channels: int = 64
    head_channels: int = 64
    pretrained_backbone: bool = True

    # Dataset split
    val_ratio: float = 0.20
    seed: int = 42

    # Training (optimized for Google Colab T4/L4 GPU with FP16 AMP)
    batch_size: int = 16
    epochs: int = 45
    lr: float = 5e-4
    weight_decay: float = 1e-4
    hm_weight: float = 1.0
    wh_weight: float = 0.1
    off_weight: float = 1.0
    grad_clip_norm: float = 5.0
    num_workers: int = 2

    # Post-processing / Inference
    max_detections: int = 50
    conf_threshold: float = 0.30
    nms_iou_threshold: float = 0.50
