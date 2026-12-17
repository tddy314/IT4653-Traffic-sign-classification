"""Detector một lớp. Frame NumPy BGR uint8, tọa độ pixel trên ảnh đầu vào."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from .utils import save_image, write_json

IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".ppm", ".tif", ".tiff"}


class TrafficSignDetector:
    def __init__(
        self, weights="best.pt", conf_threshold=0.25, imgsz=960, device=None, iou=0.6
    ):
        if not Path(weights).is_file():
            raise FileNotFoundError(weights)
        if not 0 <= conf_threshold <= 1 or not 0 < iou <= 1:
            raise ValueError("Conf hoặc IoU không hợp lệ")
        self.model = YOLO(str(weights))
        if self.model.task != "detect" or self.model.names != {0: "traffic_sign"}:
            raise ValueError("Cần best.pt đã fine-tune một lớp traffic_sign")
        self.args = {
            "conf": conf_threshold,
            "imgsz": imgsz,
            "iou": iou,
            "verbose": False,
            "device": ("cuda:0" if torch.cuda.is_available() else "cpu")
            if device is None
            else device,
        }

    def detect(self, frame, *, conf_threshold=None):
        if (
            not isinstance(frame, np.ndarray)
            or frame.dtype != np.uint8
            or frame.ndim != 3
            or frame.shape[2] != 3
        ):
            raise ValueError("Frame phải có dạng H×W×3, BGR uint8")
        args = self.args.copy()
        if conf_threshold is not None:
            if not 0 <= conf_threshold <= 1:
                raise ValueError("Conf không hợp lệ")
            args["conf"] = conf_threshold
        result = self.model.predict(frame, **args)[0]
        self.speed = result.speed
        return [
            {"bbox": box[:4], "confidence": box[4], "class_id": 0}
            for box in result.boxes.data.cpu().tolist()
        ]

    @staticmethod
    def crops(frame, detections, padding=0.0):
        if padding < 0:
            raise ValueError("padding phải không âm")
        h, w = frame.shape[:2]
        for d in detections:
            x, y, r, b = d["bbox"]
            dx, dy = (r - x) * padding, (b - y) * padding
            yield frame[
                max(0, math.floor(y - dy)) : min(h, math.ceil(b + dy)),
                max(0, math.floor(x - dx)) : min(w, math.ceil(r + dx)),
            ].copy()

    @staticmethod
    def draw(frame, detections):
        image = frame.copy()
        for d in detections:
            x, y, r, b = map(round, d["bbox"])
            cv2.rectangle(image, (x, y), (r - 1, b - 1), (0, 220, 255), 2)
            cv2.putText(
                image,
                f"sign {d['confidence']:.2f}",
                (x, max(16, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 220, 255),
                2,
                cv2.LINE_AA,
            )
        return image


def infer(detector, source, output, crop=False, padding=0.0):
    source, output = Path(source), Path(output)
    if not source.exists():
        raise FileNotFoundError(source)
    if output.resolve() in (source.resolve(), source.resolve().parent):
        raise ValueError("Dùng thư mục kết quả riêng")
    output.mkdir(parents=True, exist_ok=True)

    def process(frame, name):
        ds = detector.detect(frame)
        if crop:
            for i, patch in enumerate(detector.crops(frame, ds, padding)):
                save_image(output / "crops" / f"{name}_{i}.png", patch)
        return detector.draw(frame, ds), ds

    if source.is_dir() or source.suffix.lower() in IMAGES:
        files = (
            sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGES)
            if source.is_dir()
            else [source]
        )
        if not files:
            raise ValueError("Không có ảnh đầu vào")
        results = {}
        for path in files:
            frame = cv2.imread(str(path))
            if frame is None:
                raise ValueError(f"Lỗi đọc {path}")
            image, results[path.name] = process(frame, path.name)
            save_image(output / (path.name + ".png"), image)
        write_json(output / "detections.json", results)
        return

    cap = cv2.VideoCapture(str(source))
    writer = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25
        with (output / "detections.jsonl").open("w") as log:
            index = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                image, ds = process(frame, f"{index:06}")
                h, w = frame.shape[:2]
                image = cv2.copyMakeBorder(
                    image, 0, h % 2, 0, w % 2, cv2.BORDER_CONSTANT
                )
                if writer is None:
                    writer = cv2.VideoWriter(
                        str(output / "detected.mp4"),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        (w + w % 2, h + h % 2),
                    )
                    if not writer.isOpened():
                        raise OSError("Không mở được bộ mã hóa MP4")
                writer.write(image)
                log.write(json.dumps({"frame": index, "detections": ds}) + "\n")
                index += 1
            if not index:
                raise ValueError(f"Video không đọc được: {source}")
    finally:
        cap.release()
        if writer is not None:
            writer.release()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("--weights", default="best.pt")
    p.add_argument("--output", default="reports/inference")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--device")
    p.add_argument("--crop", action="store_true")
    p.add_argument("--padding", type=float, default=0.0)
    args = p.parse_args()
    infer(
        TrafficSignDetector(args.weights, args.conf, args.imgsz, args.device),
        args.source,
        args.output,
        args.crop,
        args.padding,
    )
