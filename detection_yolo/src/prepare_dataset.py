"""Chỉ nhận GTSDB gốc. Không quét đệ quy vào thư mục crop hoặc Extended."""

import argparse
import hashlib
import re
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from .split import choose_validation, near_groups
from .utils import (
    DATA,
    HEIGHT,
    ROOT,
    SIZES,
    WIDTH,
    YAML_TEXT,
    check_duplicates,
    paths,
    to_yolo,
    write_json,
)

CRC = [
    int(x, 16) for x in Path(__file__).with_name("scene_crc32.txt").read_text().split()
]
GT_SHA = "db798c09b81dcef250bdaaba6a07dae1a0d8c2b3d9290f958278fcd310926363"


def parse_gt(text, limit=900):
    labels = defaultdict(list)
    seen, duplicates = set(), []
    for line_no, line in enumerate(text.splitlines(), 1):
        try:
            name, left, top, right, bottom, cls = line.strip().split(";")
            if not re.fullmatch(r"\d{5}\.ppm", name) or int(name[:5]) >= limit:
                raise ValueError("ID không thuộc phạm vi")
            x, y, r, b, c = map(int, (left, top, right, bottom, cls))
            # Cả 852 dòng train khớp byte với crop theo quy ước này.
            box = [x - 1, y - 1, r, b]
            to_yolo(box)
            if not 0 <= c <= 42:
                raise ValueError("Class ngoài 0..42")
        except ValueError as error:
            raise ValueError(f"gt dòng {line_no}: {line!r} ({error})") from error
        key = (name, x, y, r, b)
        if key in seen:
            if {"box": box, "class_id": c} not in labels[int(name[:5])]:
                raise ValueError(f"Nhãn mâu thuẫn dòng {line_no}: {line}")
            duplicates.append({"line": line_no, "annotation": line})
            continue
        seen.add(key)
        labels[int(name[:5])].append({"box": box, "class_id": c})
    return labels, duplicates


def verify_full(text):
    labels, duplicates = parse_gt(text)
    normalized = "\n".join(sorted(s.strip() for s in text.splitlines()))
    if hashlib.sha256(normalized.encode()).hexdigest() != GT_SHA:
        raise ValueError("Cần gt.txt đầy đủ 900 ảnh từ FullIJCNN2013, sai SHA/phạm vi")
    return labels, duplicates


def file_map(names, count, prefix=""):
    expected = {f"{prefix}{i:05}.ppm" for i in range(count)}
    actual = [
        n
        for n in names
        if n.startswith(prefix)
        and "/" not in n[len(prefix) :]
        and n.lower().endswith(".ppm")
    ]
    if set(actual) != expected or len(actual) != count:
        raise ValueError(
            f"Ảnh thiếu/thừa/trùng: {len(actual)}/{count}, {sorted(set(actual) ^ expected)[:8]}"
        )


def convert_one(i, raw, anns):
    if zlib.crc32(raw) != CRC[i]:
        raise ValueError(f"{i:05}: sai CRC ảnh gốc, kiểm tra ID và file")
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if im is None or im.shape != (HEIGHT, WIDTH, 3) or im.dtype != np.uint8:
        raise ValueError(f"{i:05}: không đọc được ảnh RGB {WIDTH}×{HEIGHT}")
    thumb = cv2.resize(
        cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (68, 40), interpolation=cv2.INTER_AREA
    )
    row = {
        "id": f"{i:05}",
        "width": WIDTH,
        "height": HEIGHT,
        "brightness": round(float(thumb.mean()), 3),
        "pixel_sha256": hashlib.sha256(im).hexdigest(),
        "annotations": anns,
    }
    return row, thumb


def save_one(root, row, raw):
    image, label = paths(root, row)
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    current = cv2.imread(str(image)) if image.exists() else None
    if current is None or not np.array_equal(im, current):
        tmp = image.with_suffix(".tmp.png")
        if not cv2.imwrite(str(tmp), im, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
            raise OSError(image)
        tmp.replace(image)
    label.write_text(
        "".join(
            "0 " + " ".join(f"{v:.10f}" for v in to_yolo(a["box"])) + "\n"
            for a in row["annotations"]
        )
    )


def prepare(read, text, root=DATA):
    labels, duplicates = verify_full(text)
    print("Loại dòng trùng:", duplicates, flush=True)
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(4) as pool:
        rows, thumbs = zip(
            *pool.map(lambda i: convert_one(i, read(i), labels[i]), range(900))
        )
        aliases = check_duplicates(rows)
        print("ID trùng trong test chính thức:", aliases, flush=True)
        groups, pairs = near_groups(thumbs[:600])
        val = choose_validation(rows[:600], groups)
        for i, row in enumerate(rows):
            row["split"] = "test" if i >= 600 else "val" if i in val else "train"
        for split in SIZES:
            selected = [r for r in rows if r["split"] == split]
            for sub, ext in [("images", ".png"), ("labels", ".txt")]:
                folder = root / sub / split
                folder.mkdir(parents=True, exist_ok=True)
                stale = {p.name for p in folder.iterdir()} - {
                    r["id"] + ext for r in selected
                }
                if stale:
                    raise ValueError(
                        f"{folder} có file ngoài split {sorted(stale)[:3]}, dùng --output mới"
                    )
            (root / "splits").mkdir(exist_ok=True)
            (root / "splits" / f"{split}.txt").write_text(
                "".join(r["id"] + "\n" for r in selected)
            )
        print("Chuyển 900 ảnh PNG...", flush=True)
        list(
            pool.map(
                lambda i: save_one(root, rows[i], read(i)),
                [i for i, row in enumerate(rows) if row["id"] not in aliases],
            )
        )
        for alias, canonical in aliases.items():
            target = paths(root, rows[int(alias)])[0]
            source = paths(root, rows[int(canonical)])[0]
            if not target.exists():
                target.hardlink_to(source)
            save_one(root, rows[int(alias)], read(int(alias)))
        (root / "splits/test_unique.txt").write_text(
            "".join(r["id"] + "\n" for r in rows[600:] if r["id"] not in aliases)
        )
    write_json(root / "metadata/scenes.json", rows)
    write_json(
        root / "metadata/audit.json",
        {
            "seed": 42,
            "duplicate_test_ids": aliases,
            "duplicate_rows": duplicates,
            "near_pairs_id_mad": pairs,
            "original": "1-based inclusive",
            "converted": "0-based xyxy half-open",
            "gt_sha256_normalized": GT_SHA,
            "test_id_offset": 600,
        },
    )
    (root / "data.yaml").write_text(YAML_TEXT)
    from .validate import validate

    validate(root)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--full", type=Path, help="FullIJCNN2013.zip hoặc thư mục đã giải nén"
    )
    parser.add_argument("--train", type=Path, default=ROOT / "data_gtsdb")
    parser.add_argument("--test", type=Path, default=ROOT / "downloads/test.zip")
    parser.add_argument("--gt", type=Path, default=ROOT / "downloads/gt_full.txt")
    parser.add_argument("--output", type=Path, default=DATA)
    args = parser.parse_args()
    if args.full and args.full.is_dir():
        file_map([p.name for p in args.full.iterdir()], 900)
        prepare(
            lambda i: (args.full / f"{i:05}.ppm").read_bytes(),
            (args.full / "gt.txt").read_text(),
            args.output,
        )
    elif args.full:
        with ZipFile(args.full) as archive:
            file_map(archive.namelist(), 900, "FullIJCNN2013/")
            prepare(
                lambda i: archive.read(f"FullIJCNN2013/{i:05}.ppm"),
                archive.read("FullIJCNN2013/gt.txt").decode(),
                args.output,
            )
    else:
        file_map([p.name for p in args.train.iterdir()], 600)
        text = args.gt.read_text()
        verify_full(text)
        train = (args.train / "gt.txt").read_text()
        parse_gt(train, 600)
        if Counter(s.strip() for s in train.splitlines()) != Counter(
            s.strip() for s in text.splitlines() if int(s[:5]) < 600
        ):
            raise ValueError("gt train không khớp 600 ảnh đầu của Full")
        with ZipFile(args.test) as archive:
            file_map(archive.namelist(), 300, "TestIJCNN2013Download/")

            def read(i):
                if i < 600:
                    return (args.train / f"{i:05}.ppm").read_bytes()
                return archive.read(f"TestIJCNN2013Download/{i - 600:05}.ppm")

            prepare(read, text, args.output)


if __name__ == "__main__":
    main()
