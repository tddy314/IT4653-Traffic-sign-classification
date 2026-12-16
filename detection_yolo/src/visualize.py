"""Chọn 12 ảnh mỗi split, vẽ từ TXT đã xuất (không dùng box metadata)."""

import cv2
import numpy as np

from .utils import DATA, HEIGHT, REPORTS, WIDTH, paths, read_boxes, records, save_image


def select(rows, root):
    boxes = {r["id"]: read_boxes(paths(root, r)[1]) for r in rows}

    def area(box):
        x, y, r, b = box
        return (r - x) * (b - y)

    def edge(box):
        x, y, r, b = box
        return min(x, y, WIDTH - r, HEIGHT - b)

    used = set()
    for tag, key in [
        ("small", lambda r: min(map(area, boxes[r["id"]]), default=np.inf)),
        ("many", lambda r: -len(boxes[r["id"]])),
        ("negative", lambda r: len(boxes[r["id"]])),
        ("edge", lambda r: min(map(edge, boxes[r["id"]]), default=np.inf)),
        ("dark", lambda r: r["brightness"]),
        ("bright", lambda r: -r["brightness"]),
    ]:
        candidates = sorted((r for r in rows if r["id"] not in used), key=key)
        for row in candidates[:2]:
            used.add(row["id"])
            yield tag, row, boxes[row["id"]]


def draw(image, boxes, color=(35, 230, 255)):
    for box in boxes:
        x, y, r, b = map(round, box)
        cv2.rectangle(image, (x, y), (r - 1, b - 1), (0, 0, 0), 4)
        cv2.rectangle(image, (x, y), (r - 1, b - 1), color, 2)
    return image


def visualize(root=DATA, output=REPORTS):
    for split in ("train", "val"):
        tiles = []
        for tag, row, boxes in select(
            [r for r in records(root) if r["split"] == split], root
        ):
            im = draw(cv2.imread(str(paths(root, row)[0])), boxes)
            name = f"{split}_{tag}_{row['id']}"
            save_image(output / "samples" / (name + ".png"), im)
            tile = cv2.resize(im, (680, 400), interpolation=cv2.INTER_AREA)
            tile = cv2.copyMakeBorder(
                tile, 32, 0, 0, 0, cv2.BORDER_CONSTANT, value=(42, 32, 20)
            )
            cv2.putText(
                tile,
                f"{name}   |   {len(boxes)} boxes",
                (12, 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 245, 210),
                1,
                cv2.LINE_AA,
            )
            tiles.append(tile)
        grid = np.vstack([np.hstack(tiles[i : i + 3]) for i in range(0, len(tiles), 3)])
        save_image(output / f"{split}_preview.jpg", grid)


if __name__ == "__main__":
    visualize()
