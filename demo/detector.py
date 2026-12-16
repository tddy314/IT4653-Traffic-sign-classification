"""Load the trained CenterNet-FPN detector and run inference on RGB PIL images."""
import io
import os
import sys
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DETECTION_DIR = PROJECT_ROOT / 'detection'
DEFAULT_DETECTOR_CHECKPOINT = DETECTION_DIR / 'checkpoints' / 'best_detector.pt'
COLAB_ARCHIVE = DETECTION_DIR / 'checkpoints' / 'gtsdb_colab_results.zip'

if str(DETECTION_DIR) not in sys.path:
    sys.path.insert(0, str(DETECTION_DIR))

from src.config import CATEGORY_COLORS, CATEGORY_NAMES, IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from src.metrics import decode_centernet_predictions  # noqa: E402
from src.model import TrafficSignCenterNet  # noqa: E402

CATEGORY_VI_NAMES: List[str] = [
    'Biển cấm',
    'Biển cảnh báo',
    'Biển hiệu lệnh',
    'Biển báo khác',
]


class Detector:
    name = 'CenterNet'

    def __init__(self, checkpoint_path: str | Path | None = None):
        source = Path(
            checkpoint_path or os.environ.get('GTSDB_CHECKPOINT', str(DEFAULT_DETECTOR_CHECKPOINT))
        ).expanduser()
        if not source.is_file():
            raise FileNotFoundError(f'Không tìm thấy checkpoint detection: {source}')

        self.device = torch.device('cpu')
        torch.set_num_threads(min(4, os.cpu_count() or 1))

        # Both saved optimizers contain NumPy float64 scalars. Only allow
        # these extra types, even when loading the archive produced by Colab.
        if np.lib.NumpyVersion(np.__version__) >= '2.0.0':
            from numpy._core.multiarray import scalar
        else:
            from numpy.core.multiarray import scalar
        weights = source
        if source.suffix.lower() == '.zip':
            with zipfile.ZipFile(source) as archive:
                weights = io.BytesIO(archive.read('checkpoints/best_detector.pt'))
        with torch.serialization.safe_globals([scalar, np.dtype, type(np.dtype('float64'))]):
            checkpoint = torch.load(weights, map_location=self.device, weights_only=True)
        cfg = checkpoint.get('config', {})

        self.num_classes = int(cfg.get('num_classes', 4))
        self.fpn_channels = int(cfg.get('fpn_channels', 64))
        self.head_channels = int(cfg.get('head_channels', 64))
        self.in_w = int(cfg.get('input_width', 816))
        self.in_h = int(cfg.get('input_height', 480))
        self.down_stride = int(cfg.get('down_stride', 4))
        self.max_detections = int(cfg.get('max_detections', 50))
        self.default_conf_threshold = float(cfg.get('conf_threshold', 0.30))
        self.default_nms_iou_threshold = float(cfg.get('nms_iou_threshold', 0.50))
        self.epoch = int(checkpoint.get('epoch', 0))

        self.model = TrafficSignCenterNet(
            num_classes=self.num_classes,
            fpn_channels=self.fpn_channels,
            head_channels=self.head_channels,
            pretrained_backbone=False,
        ).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        self.model.eval()

        self.mean = np.array(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
        self.std = np.array(IMAGENET_STD, dtype=np.float32)[:, None, None]
        self.lock = threading.Lock()

        with torch.inference_mode():
            self.model(torch.zeros(1, 3, self.in_h, self.in_w, device=self.device))

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        resized = image.resize((self.in_w, self.in_h), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
        arr = (arr - self.mean) / self.std
        return torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0)

    def detect(
        self,
        image: Image.Image,
        conf_threshold: float | None = None,
        nms_iou_threshold: float | None = None,
        classifier: Any | None = None,
    ) -> Dict[str, Any]:
        conf = self.default_conf_threshold if conf_threshold is None else float(conf_threshold)
        nms_iou = self.default_nms_iou_threshold if nms_iou_threshold is None else float(nms_iou_threshold)

        orig_w, orig_h = image.size
        inputs = self.preprocess(image).to(self.device)

        with self.lock, torch.inference_mode():
            start = time.perf_counter()
            outputs = self.model(inputs)
            decoded = decode_centernet_predictions(
                outputs,
                orig_sizes=[(orig_w, orig_h)],
                input_size=(self.in_w, self.in_h),
                down_stride=self.down_stride,
                topk=self.max_detections,
                conf_threshold=conf,
                nms_iou_threshold=nms_iou,
            )[0]
            detect_ms = (time.perf_counter() - start) * 1000.0

        detections: List[Dict[str, Any]] = []
        classify_ms = 0.0
        for idx, (box, cls_id, score) in enumerate(
            zip(decoded['boxes'], decoded['labels'], decoded['scores']), start=1
        ):
            cls_int = int(cls_id)
            x1, y1, x2, y2 = [float(v) for v in box]
            item: Dict[str, Any] = {
                'id': idx,
                'bbox_xyxy': [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                'class_id': cls_int,
                'label': CATEGORY_VI_NAMES[cls_int],
                'label_en': CATEGORY_NAMES[cls_int],
                'color': CATEGORY_COLORS[cls_int],
                'confidence': round(float(score), 4),
            }

            if classifier is not None:
                left = max(0, min(orig_w - 1, int(round(x1))))
                top = max(0, min(orig_h - 1, int(round(y1))))
                right = max(left + 1, min(orig_w, int(round(x2))))
                bottom = max(top + 1, min(orig_h, int(round(y2))))
                crop = image.crop((left, top, right, bottom))
                cls_result = classifier.predict(crop)
                classify_ms += cls_result['inference_ms']
                item['classification'] = cls_result['prediction']

            detections.append(item)

        return {
            'num_detections': len(detections),
            'detections': detections,
            'inference_ms': round(detect_ms, 2),
            'classification_ms': round(classify_ms, 2),
            'image': {'width': orig_w, 'height': orig_h},
            'conf_threshold': conf,
            'nms_iou_threshold': nms_iou,
            'model': 'centernet_resnet18_fpn',
            'device': str(self.device),
        }
