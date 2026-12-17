"""Rà soát sau đánh giá. Không đổi nhãn, ngưỡng hay metric theo Extended."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from .evaluate import iou
from .utils import ROOT, write_json


def review(folder, extended):
    split = json.loads((folder / "metrics.json").read_text())["split"]
    rows = json.loads((folder / "matches.json").read_text())
    part = "test" if split == "test" else "train"
    extra = defaultdict(list)
    if extended.is_dir():
        for row in (extended / part / f"GT_{part}.txt").read_text().splitlines():
            name, *values = row.split(";")
            # Chỉ dùng hình học gần đúng. ID của Extended thuộc hệ nhãn riêng.
            stem = f"{int(Path(name).stem) + (600 if part == 'test' else 0):05}"
            if stem not in rows:
                continue
            x, y, r, b, c = map(int, values)
            box = [x - 1, y - 1, r, b]
            if all(iou(box, g) < 0.5 for g in rows[stem]["gt"]):
                extra[stem].append((box, c))
    counts = Counter()
    candidates = []
    with (folder / "fp_candidates.csv").open() as f:
        for row in csv.DictReader(f):
            stem = row["id"]
            box = rows[stem]["fp"][int(row["index"])]["bbox"]
            overlap, cls = max(
                ((iou(box, b), c) for b, c in extra[stem]), default=(0, None)
            )
            manual = row["manual_label"].strip() or "unreviewed"
            counts[manual] += 1
            if overlap >= 0.5:
                candidates.append(
                    {
                        "id": stem,
                        "fp_index": int(row["index"]),
                        "extended_id": cls,
                        "iou": overlap,
                        "manual_label": manual,
                    }
                )
    report = {
        "manual_counts": dict(counts),
        "extended_available": extended.is_dir(),
        "possible_extra_signs": candidates,
    }
    write_json(folder / "review.json", report)
    print(counts, "Cần kiểm tra trực quan các giao với biển bổ sung:", len(candidates))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--extended",
        type=Path,
        default=ROOT / "Traffic-Sign-Recognition-master/Extended GTSDB",
    )
    args = p.parse_args()
    review(args.folder, args.extended)
