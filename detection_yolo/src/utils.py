"""Tọa độ nội bộ xyxy, gốc 0, biên phải và dưới mở."""

import hashlib
import json
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset"
REPORTS = ROOT / "reports"
SIZES = {"train": 540, "val": 60, "test": 300}
WIDTH, HEIGHT = 1360, 800
YAML_TEXT = """train: images/train
val: images/val
test: images/test
names:
  0: traffic_sign
"""


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def records(root=DATA):
    return json.loads((root / "metadata/scenes.json").read_text())


def size_group(box):
    x, y, r, b = box
    area = (r - x) * (b - y)
    return "small" if area < 32**2 else "medium" if area < 96**2 else "large"


def group(cls):
    if cls in (*range(6), 7, 8, 9, 10, 15, 16):
        return "prohibitory"
    if cls == 11 or 18 <= cls <= 31:
        return "danger"
    return "mandatory" if 33 <= cls <= 40 else "other"


def to_yolo(box, w=WIDTH, h=HEIGHT):
    x, y, r, b = box
    if not (0 <= x < r <= w and 0 <= y < b <= h):
        raise ValueError(f"Box ngoài ảnh hoặc rỗng: {box}")
    return (x + r) / (2 * w), (y + b) / (2 * h), (r - x) / w, (b - y) / h


def from_yolo(line, w=WIDTH, h=HEIGHT):
    cls, *values = line.split()
    x, y, a, b = map(float, values)
    if cls != "0" or not all(0 <= v <= 1 for v in (x, y, a, b)) or min(a, b) <= 0:
        raise ValueError(f"Nhãn không hợp lệ: {line}")
    box = [(x - a / 2) * w, (y - b / 2) * h, (x + a / 2) * w, (y + b / 2) * h]
    if min(box[:2]) < -1e-5 or box[2] > w + 1e-5 or box[3] > h + 1e-5:
        raise ValueError(f"Box vượt biên: {line}")
    return box


def read_boxes(path):
    return [from_yolo(line) for line in path.read_text().splitlines()]


def save_image(path, im):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), im):
        raise OSError(path)


def paths(root, rec):
    split, stem = rec["split"], rec["id"]
    return root / "images" / split / (stem + ".png"), root / "labels" / split / (
        stem + ".txt"
    )


def check_duplicates(rows):
    seen = {}
    aliases = {}
    for row in rows:
        key = row["pixel_sha256"]
        if key in seen:
            aliases[row["id"]] = seen[key]
        else:
            seen[key] = row["id"]
    if aliases != {"00881": "00613"}:
        raise ValueError(
            f"Trùng ảnh ngoài cặp test đã xác minh hoặc sai dữ liệu: {aliases}"
        )
    return aliases
