"""mAP bởi Ultralytics, phân tích riêng ở một ngưỡng cố định bằng ghép 1-1."""

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .detect import TrafficSignDetector
from .utils import (
    DATA,
    paths,
    read_boxes,
    records,
    save_image,
    sha,
    size_group,
    write_json,
)
from .visualize import draw

MATCH_IOU = 0.50
NMS_IOU = 0.60
FLOOR = 0.001


def iou(a, b):
    x, y, r, d = a
    u, v, s, t = b
    inter = max(0, min(r, s) - max(x, u)) * max(0, min(d, t) - max(y, v))
    return inter / max((r - x) * (d - y) + (s - u) * (t - v) - inter, 1e-12)


def match(gt, predictions, threshold):
    remaining = set(range(len(gt)))
    matches, fp = [], []
    for d in sorted(predictions, key=lambda d: -d["confidence"]):
        if d["confidence"] < threshold:
            break
        overlaps = [iou(d["bbox"], box) for box in gt]
        overlap, idx = max(((overlaps[i], i) for i in remaining), default=(0, None))
        if overlap >= MATCH_IOU:
            remaining.remove(idx)
            matches.append(dict(**d, gt_index=idx, iou=overlap))
        else:
            top = max(overlaps, default=0)
            reason = (
                "duplicate"
                if top >= MATCH_IOU
                else "localization"
                if top >= 0.1
                else "review"
            )
            fp.append(dict(**d, best_iou=top, reason=reason))
    return matches, fp, sorted(remaining)


def scores(tp, fp, fn):
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
    }


def select_threshold(samples):
    # Thêm dự đoán từ cao xuống thấp không thay đổi các cặp đã ghép.
    positives, negatives = [], []
    total = 0
    for gt, pred in samples.values():
        tp, fp, _ = match(gt, pred, FLOOR)
        positives.extend(d["confidence"] for d in tp)
        negatives.extend(d["confidence"] for d in fp)
        total += len(gt)
    curve = []
    for c in [FLOOR] + [i / 100 for i in range(1, 100)]:
        tp = sum(v >= c for v in positives)
        fp = sum(v >= c for v in negatives)
        curve.append(dict(conf=c, **scores(tp, fp, total - tp)))
    return max(curve, key=lambda m: (m["f1"], m["recall"], -m["fp"], m["conf"]))[
        "conf"
    ], curve


def history_plot(path, dest):
    if not path.is_file():
        print(f"Không tìm thấy lịch sử train {path}, bỏ biểu đồ epoch")
        return
    with path.open() as f:
        rows = [
            {k.strip(): float(v) for k, v in row.items()} for row in csv.DictReader(f)
        ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax, key in zip(axes.flat, ("box_loss", "cls_loss", "dfl_loss", "mAP")):
        names = (
            [f"{s}/{key}" for s in ("train", "val")]
            if key != "mAP"
            else ["metrics/mAP50(B)", "metrics/mAP50-95(B)"]
        )
        for name in names:
            ax.plot([r["epoch"] for r in rows], [r[name] for r in rows], label=name)
        ax.set_xlabel("Epoch")
        ax.legend()
    fig.savefig(dest, dpi=150)
    plt.close(fig)


def summarize(samples, threshold, output, image_dir):
    counts = Counter()
    seen, found = Counter(), Counter()
    example_counts = Counter()
    details = {}
    review = []
    for stem, (gt, pred) in samples.items():
        tp, fp, fn = match(gt, pred, threshold)
        seen.update(map(size_group, gt))
        found.update(size_group(gt[d["gt_index"]]) for d in tp)
        counts.update({"tp": len(tp), "fp": len(fp), "fn": len(fn)})
        counts.update(d["reason"] for d in fp)
        loose = [d for d in tp if d["iou"] < 0.75]
        counts["loose_tp"] += len(loose)
        missed = [{"bbox": gt[i], "size": size_group(gt[i])} for i in fn]
        details[stem] = {"gt": gt, "tp": tp, "fp": fp, "fn": missed}
        for i, d in enumerate(fp):
            review.append([stem, i, *d["bbox"], d["confidence"], d["reason"], ""])
        tags = []
        if tp:
            tags.append("tp")
        if fp:
            tags.append("fp")
        if fn:
            tags.append("fn")
        if any(d["size"] == "small" for d in missed):
            tags.append("small_fn")
        if loose or any(d["reason"] == "localization" for d in fp):
            tags.append("localization")
        for tag in tags:
            if example_counts[tag] >= 8:
                continue
            im = cv2.imread(str(image_dir / (stem + ".png")))
            draw(im, gt, (255, 200, 50))
            draw(im, [d["bbox"] for d in tp], (30, 230, 35))
            draw(im, [d["bbox"] for d in fp], (30, 40, 250))
            draw(im, [d["bbox"] for d in missed], (0, 180, 255))
            save_image(output / "examples" / tag / (stem + ".jpg"), im)
            example_counts[tag] += 1
    write_json(output / "matches.json", details)
    with (output / "fp_candidates.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "id",
                "index",
                "x1",
                "y1",
                "x2",
                "y2",
                "confidence",
                "reason",
                "manual_label",
            ]
        )
        writer.writerows(review)
    metrics = scores(counts["tp"], counts["fp"], counts["fn"])
    metrics["by_size"] = {
        k: {
            "gt": seen[k],
            "tp": found[k],
            "fn": seen[k] - found[k],
            "recall": found[k] / seen[k] if seen[k] else None,
        }
        for k in ("small", "medium", "large")
    }
    metrics["fp_types"] = {
        k: counts[k] for k in ("localization", "duplicate", "review")
    }
    metrics["tp_iou_below_075"] = counts["loose_tp"]
    # Không có định nghĩa TN duy nhất cho detection.
    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    mat = np.array([[counts["tp"], counts["fp"]], [counts["fn"], 0]])
    ax.imshow(mat, cmap="Blues")
    for (i, j), v in np.ndenumerate(mat):
        ax.text(
            j,
            i,
            "—" if i == j == 1 else str(v),
            ha="center",
            va="center",
            color="white" if v > 0.5 * mat.max() else "black",
            fontsize=16,
        )
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["sign", "background"],
        yticklabels=["sign", "background"],
        xlabel="Ground truth",
        ylabel="Prediction",
        title=f"IoU ≥ {MATCH_IOU}  |  conf ≥ {threshold:g}",
    )
    fig.savefig(output / "confusion_fixed.png", dpi=150)
    plt.close(fig)
    return metrics


def evaluate(
    weights, dataset=DATA, device="cpu", imgsz=960, run_test=False, output=None
):
    weights, dataset = Path(weights).resolve(), Path(dataset).resolve()
    if weights.name != "best.pt" or not weights.is_file():
        raise ValueError("Chọn weights/best.pt")
    split = "test" if run_test else "val"
    run = weights.parents[1] if weights.parent.name == "weights" else weights.parent
    root = Path(output).resolve() if output else run / "metrics"
    policy = root / "val" / "threshold.json"
    signature = {
        "weights_sha256": sha(weights),
        "imgsz": imgsz,
        "nms_iou": NMS_IOU,
        "match_iou": MATCH_IOU,
        "dataset_sha256": sha(dataset / "metadata/scenes.json"),
    }
    if run_test:
        if not policy.is_file():
            raise ValueError("Phải chốt ngưỡng trên validation trước")
        saved = json.loads(policy.read_text())
        threshold = saved.pop("conf")
        if saved != signature:
            raise ValueError("Checkpoint/dữ liệu/cấu hình khác lần chốt validation")
    dest = root / split
    dest.mkdir(parents=True, exist_ok=True)
    detector = TrafficSignDetector(weights, FLOOR, imgsz, device, NMS_IOU)
    result = detector.model.val(
        data=str(dataset / "data.yaml"),
        split=split,
        device=device,
        imgsz=imgsz,
        conf=FLOOR,
        iou=NMS_IOU,
        plots=True,
        batch=1,
        workers=0,
        project=str(dest),
        name="ultralytics",
        exist_ok=True,
        augment=False,
        verbose=False,
        rect=True,
    )
    samples, elapsed, forward = {}, [], []
    for row in records(dataset):
        if row["split"] != split:
            continue
        path, label = paths(dataset, row)
        frame = cv2.imread(str(path))
        if not samples:
            detector.detect(frame)  # warmup
        t = time.perf_counter()
        pred = detector.detect(frame)
        elapsed.append((time.perf_counter() - t) * 1000)
        forward.append(detector.speed["inference"])
        samples[row["id"]] = read_boxes(label), pred
    if not samples:
        raise ValueError("Split rỗng")
    if not run_test:
        threshold, curve = select_threshold(samples)
        write_json(dest / "threshold_sweep.json", curve)
        history_plot(run / "results.csv", dest / "training_history.png")
    metrics = summarize(samples, threshold, dest, dataset / "images" / split)
    if run_test:
        unique_ids = (dataset / "splits/test_unique.txt").read_text().splitlines()
        unique = {k: samples[k] for k in unique_ids}
        unique_metrics = summarize(
            unique, threshold, dest / "unique", dataset / "images" / split
        )
        metrics["unique_at_fixed_threshold"] = dict(
            images=len(unique), **unique_metrics
        )
    metrics.update(
        **signature,
        conf=threshold,
        split=split,
        images=len(samples),
        device=str(device),
        map50=float(result.box.map50),
        map50_95=float(result.box.map),
        ap_conf_floor=FLOOR,
        forward_ms=float(np.mean(forward)),
        latency_ms=float(np.mean(elapsed)),
        fps=1000 / float(np.mean(elapsed)),
        batch=1,
    )
    write_json(dest / "metrics.json", metrics)
    if not run_test:
        write_json(policy, dict(**signature, conf=threshold))
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    evaluate(args.weights, device=args.device, imgsz=args.imgsz, run_test=args.test)
