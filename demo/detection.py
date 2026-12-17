"""Bridge SignLab's RGB images and the single-class GTSDB YOLO detector."""
import math
import os
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
YOLO_CHECKPOINT = ROOT / 'detection_yolo' / 'best.pt'


class DetectorError(RuntimeError):
    """A local detector could not be configured or loaded."""


def sign_crop(image, box):
    x1, y1, x2, y2 = box
    dx, dy = 0.20 * (x2 - x1), 0.20 * (y2 - y1)
    return image.crop((max(0, int(x1 - dx)), max(0, int(y1 - dy)),
                       min(image.width, math.ceil(x2 + dx)), min(image.height, math.ceil(y2 + dy))))


class YoloDetector:
    name = 'YOLO11s'
    epoch = None  # Ultralytics strips the epoch from the final best.pt.

    def __init__(self, weights):
        from detection_yolo.src.detect import TrafficSignDetector

        self.network = TrafficSignDetector(weights=weights)
        self.device = self.network.args['device']
        self.lock = threading.Lock()

    def detect(self, image: Image.Image, conf_threshold=0.30, classifier=None):
        # Ultralytics handles letterboxing, NMS and mapping boxes to the original frame.
        frame = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
        with self.lock:
            start = time.perf_counter()
            predictions = self.network.detect(frame, conf_threshold=conf_threshold)
            elapsed = (time.perf_counter() - start) * 1000

        detections = []
        classify_ms = 0.0
        for pred in predictions:
            x1, y1, x2, y2 = pred['bbox']
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            item = dict(id=len(detections)+1, bbox_xyxy=pred['bbox'], class_id=0,
                        label='Biển báo', label_en='traffic_sign', color='#00D6AF',
                        confidence=pred['confidence'])
            if classifier is not None:
                result = classifier.predict(sign_crop(image, pred['bbox']))
                item['classification'] = result['prediction']
                classify_ms += result['inference_ms']
            detections.append(item)
        return dict(num_detections=len(detections), detections=detections,
                    image=dict(width=image.width, height=image.height),
                    inference_ms=round(elapsed, 2), classification_ms=round(classify_ms, 2),
                    model=self.name, device=self.device, conf_threshold=conf_threshold,
                    nms_iou_threshold=self.network.args['iou'])


def load_detector(checkpoint=None, backend=None):
    source = checkpoint or os.getenv('GTSDB_CHECKPOINT')
    backend = backend or os.getenv('SIGNLAB_DETECTOR')
    if not backend:
        # Preserve the original CLI/ENV overrides for the two CenterNet releases.
        legacy = source and (Path(source).suffix.lower() == '.zip' or
                             Path(source).name in ('best_detector.pt', 'last_detector.pt'))
        backend = 'centernet' if legacy else 'yolo'
    if backend not in ('yolo', 'centernet'):
        raise DetectorError('SIGNLAB_DETECTOR phải là yolo hoặc centernet.')
    try:
        if backend == 'centernet':
            from demo.detector import COLAB_ARCHIVE, DEFAULT_DETECTOR_CHECKPOINT, Detector
            default = COLAB_ARCHIVE if COLAB_ARCHIVE.is_file() else DEFAULT_DETECTOR_CHECKPOINT
            return Detector(source or default)
        weights = Path(source or YOLO_CHECKPOINT).expanduser()
        if not weights.is_file():
            raise DetectorError('Thiếu trọng số YOLO. Kiểm tra detection_yolo/best.pt hoặc GTSDB_CHECKPOINT.')
        return YoloDetector(weights)
    except DetectorError:
        raise
    except Exception as exc:
        raise DetectorError(f'Không nạp được {backend}. Kiểm tra trọng số và requirements-demo.txt.') from exc
