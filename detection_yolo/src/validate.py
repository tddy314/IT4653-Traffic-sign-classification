"""Đọc lại PNG + nhãn, kiểm tra từng pixel, hai chiều tọa độ và leakage."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml

from .utils import (
    DATA,
    HEIGHT,
    SIZES,
    WIDTH,
    YAML_TEXT,
    check_duplicates,
    paths,
    read_boxes,
    records,
)


def check_row(root, row):
    image, label = paths(root, row)
    im = cv2.imread(str(image), cv2.IMREAD_UNCHANGED)
    if (
        im is None
        or im.shape != (HEIGHT, WIDTH, 3)
        or hashlib.sha256(im).hexdigest() != row["pixel_sha256"]
    ):
        raise ValueError(f"PNG sai pixel/kích thước: {image}")
    try:
        boxes = read_boxes(label)
    except ValueError as ex:
        raise ValueError(f"{label}: {ex}") from ex
    target = [a["box"] for a in row["annotations"]]
    if (
        len(boxes) != len(target)
        or len(set(map(tuple, target))) != len(target)
        or any(a["class_id"] not in range(43) for a in row["annotations"])
    ):
        raise ValueError(f"Số lượng, lớp hoặc nhãn trùng: {label}")
    error = float(np.max(np.abs(np.array(boxes) - target))) if boxes else 0.0
    if error > 1e-5:
        raise ValueError(f"{label} lệch {error} pixel")
    return error


def validate(root=DATA):
    root = Path(root)
    if yaml.safe_load((root / "data.yaml").read_text()) != yaml.safe_load(YAML_TEXT):
        raise ValueError("data.yaml không đúng cấu trúc một lớp")
    rows = records(root)
    if len(rows) != 900:
        raise ValueError("Thiếu ảnh")
    aliases = check_duplicates(rows)
    if [r["id"] for r in rows[600:] if r["id"] not in aliases] != (
        root / "splits/test_unique.txt"
    ).read_text().splitlines():
        raise ValueError("Sai danh sách test duy nhất")
    for i, row in enumerate(rows):
        if row["id"] != f"{i:05}" or (i >= 600) != (row["split"] == "test"):
            raise ValueError(f"Sai ID hoặc rò rỉ test: {row['id']}")
    audit = json.loads((root / "metadata/audit.json").read_text())
    for a, b, _ in audit["near_pairs_id_mad"]:
        if rows[a]["split"] != rows[b]["split"]:
            raise ValueError(f"Cặp gần trùng khác split: {a}, {b}")
    for split, n in SIZES.items():
        ids = [r["id"] for r in rows if r["split"] == split]
        if (
            len(ids) != n
            or ids != (root / "splits" / f"{split}.txt").read_text().splitlines()
        ):
            raise ValueError(f"Sai danh sách ID {split}")
        for key, ext in (("images", ".png"), ("labels", ".txt")):
            if sorted(p.name for p in (root / key / split).iterdir()) != [
                i + ext for i in ids
            ]:
                raise ValueError(f"File thiếu/thừa trong {key}/{split}")
    with ThreadPoolExecutor(4) as pool:
        error = max(pool.map(lambda r: check_row(root, r), rows))
    print(
        f"OK {SIZES}, {sum(len(r['annotations']) for r in rows)} boxes, sai số tối đa {error:.3g} px"
    )
    return error


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DATA)
    validate(parser.parse_args().dataset)
