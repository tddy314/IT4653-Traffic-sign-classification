"""Thống kê mô tả trên nhãn gốc, kích thước trước letterbox."""

from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .utils import HEIGHT, REPORTS, SIZES, WIDTH, group, records, size_group, write_json


def statistics(rows):
    anns = [a for r in rows for a in r["annotations"]]
    cls = Counter(a["class_id"] for a in anns)
    sizes = Counter(size_group(a["box"]) for a in anns)
    dims = np.array([(r - x, b - y) for x, y, r, b in (a["box"] for a in anns)])
    areas = dims.prod(1)

    def describe(v):
        return dict(
            zip(
                ("min", "q25", "median", "q75", "max"),
                np.percentile(v, [0, 25, 50, 75, 100]).tolist(),
            )
        )

    return {
        "images": len(rows),
        "boxes": len(anns),
        "negatives": sum(not r["annotations"] for r in rows),
        "per_class": {i: cls[i] for i in range(43)},
        "groups": Counter(group(a["class_id"]) for a in anns),
        "size_counts": sizes,
        "small_images": sum(
            any(size_group(a["box"]) == "small" for a in r["annotations"]) for r in rows
        ),
        "width": describe(dims[:, 0]),
        "height": describe(dims[:, 1]),
        "area": describe(areas),
        "area_percent": describe(areas * 100 / (WIDTH * HEIGHT)),
        "signs_per_scene": Counter(len(r["annotations"]) for r in rows),
    }


def main():
    rows = records()
    stats = {s: statistics([r for r in rows if r["split"] == s]) for s in SIZES}
    stats["all"] = statistics(rows)
    write_json(REPORTS / "statistics.json", stats)
    for key, item in stats.items():
        print(
            key,
            item["images"],
            item["boxes"],
            item["negatives"],
            item["size_counts"],
            item["area_percent"],
        )
    # Các biểu đồ dùng cho quyết định huấn luyện chỉ mô tả 600 ảnh phát triển.
    dev = rows[:600]
    d = statistics(dev)
    boxes = [a["box"] for r in dev for a in r["annotations"]]
    w, h = np.array([(r - x, b - y) for x, y, r, b in boxes]).T
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    fig.suptitle(
        "GTSDB  •  600 ảnh train và validation ở độ phân giải gốc", fontsize=16
    )
    a, b, c, e = axes.flat
    a.bar(d["per_class"].keys(), d["per_class"].values(), color="#116466")
    a.set(xlabel="ID lớp gốc", ylabel="Số biển", xticks=range(0, 43, 3))
    b.hist([w, h], bins=20, label=["Rộng", "Cao"], color=["#116466", "#d28242"])
    b.legend()
    b.set(xlabel="Kích thước (px)", ylabel="Số biển")
    c.hist(w * h * 100 / (HEIGHT * WIDTH), bins=35, color="#38669b")
    c.axvline(32**2 * 100 / (HEIGHT * WIDTH), color="#c24734", label="Ngưỡng 32² px")
    c.set(xlabel="Diện tích biển / diện tích ảnh (%)", ylabel="Số biển")
    c.legend()
    e.bar(d["signs_per_scene"].keys(), d["signs_per_scene"].values(), color="#116466")
    e.set(xlabel="Số biển trong ảnh", ylabel="Số ảnh")
    fig.savefig(REPORTS / "distribution.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
