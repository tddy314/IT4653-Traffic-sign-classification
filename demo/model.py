"""Load the chosen classifier and reproduce its training preprocessing."""
import hashlib
import io
import os
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
# Ultralytics replaces Image.open on import and tries to install HEIF support
# on decode failures. Keep Pillow's own decoder for untrusted uploads.
from PIL.Image import open as open_image
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = PROJECT_ROOT / 'outputs/classification/cnn_improved_20261207T062927488806Z.zip'
EXPECTED_HASH = '4345d2725d6d0e2bacf67bc9a355d9bcecd619816d673a9397b4d59f610877c0'
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000

VI_NAMES = [
    'Giới hạn tốc độ 20 km/h', 'Giới hạn tốc độ 30 km/h', 'Giới hạn tốc độ 50 km/h',
    'Giới hạn tốc độ 60 km/h', 'Giới hạn tốc độ 70 km/h', 'Giới hạn tốc độ 80 km/h',
    'Hết giới hạn tốc độ 80 km/h', 'Giới hạn tốc độ 100 km/h', 'Giới hạn tốc độ 120 km/h',
    'Cấm vượt', 'Cấm xe trên 3,5 tấn vượt', 'Ưu tiên tại giao lộ tiếp theo',
    'Đường ưu tiên', 'Nhường đường', 'Dừng lại', 'Cấm các phương tiện',
    'Cấm xe trên 3,5 tấn', 'Cấm đi vào', 'Cảnh báo nguy hiểm',
    'Ngoặt nguy hiểm bên trái', 'Ngoặt nguy hiểm bên phải', 'Đường ngoằn ngoèo',
    'Đường gồ ghề', 'Đường trơn', 'Đường hẹp bên phải', 'Công trường',
    'Đèn tín hiệu giao thông', 'Người đi bộ', 'Trẻ em qua đường', 'Xe đạp qua đường',
    'Cảnh báo băng tuyết', 'Động vật hoang dã', 'Hết mọi hạn chế tốc độ và vượt',
    'Rẽ phải phía trước', 'Rẽ trái phía trước', 'Chỉ được đi thẳng',
    'Đi thẳng hoặc rẽ phải', 'Đi thẳng hoặc rẽ trái', 'Đi về phía bên phải',
    'Đi về phía bên trái', 'Vòng xuyến', 'Hết cấm vượt', 'Hết cấm xe trên 3,5 tấn vượt',
]


class ImprovedCNN(nn.Module):
    def __init__(self, num_classes=43, dropout=0.4):
        super().__init__()
        layers, channels = [], 3
        for output_channels, p in [(32, 0.1), (64, 0.15), (128, 0.2)]:
            layers.extend([nn.Conv2d(channels, output_channels, 3, padding=1, bias=False),
                           nn.BatchNorm2d(output_channels), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout2d(p)])
            channels = output_channels
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(128 * 4 * 4, 256),
                                        nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


class InvalidImage(ValueError):
    pass


def decode_image(content):
    if not content:
        raise InvalidImage('Ảnh trống. Hãy chọn một ảnh khác.')
    if len(content) > MAX_BYTES:
        raise InvalidImage('Ảnh vượt quá giới hạn 10 MB.')
    try:
        with open_image(io.BytesIO(content)) as source:
            if source.format not in {'JPEG', 'PNG', 'WEBP', 'BMP', 'PPM'}:
                raise InvalidImage('Định dạng chưa hỗ trợ. Hãy dùng JPG, PNG, WebP hoặc BMP.')
            if source.width * source.height > MAX_PIXELS:
                raise InvalidImage('Ảnh quá lớn. Hãy giảm xuống dưới 20 triệu pixel.')
            image = ImageOps.exif_transpose(source).convert('RGB')
            image.load()
            return image
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise InvalidImage('Không đọc được ảnh. Hãy chọn tệp ảnh hợp lệ.') from exc


def preprocess(image):
    resized = image.resize((32, 32), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(resized, dtype=np.float32, copy=True) / 255.0).permute(2, 0, 1).contiguous()


class Classifier:
    def __init__(self):
        source = Path(os.environ.get('GTSRB_CHECKPOINT', str(DEFAULT_SOURCE))).expanduser()
        if not source.is_file():
            raise FileNotFoundError(f'Không tìm thấy checkpoint: {source}')
        if source.suffix.lower() == '.zip':
            with zipfile.ZipFile(source) as archive:
                payload = archive.read('best_model.pt')
        else:
            payload = source.read_bytes()
        # The demo is intentionally tied to the chosen, already evaluated model.
        if hashlib.sha256(payload).hexdigest() != EXPECTED_HASH:
            raise ValueError('Checkpoint khác lượt cnn_improved đã chọn cho demo.')
        checkpoint = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=True)
        cfg = checkpoint['config']
        if (cfg['model'] != 'ImprovedCNN' or cfg['image_size'] != 32 or cfg['num_classes'] != 43
                or cfg['class_weighting'] or cfg['split_id'] != '870e38085b4b3169'):
            raise ValueError('Cấu hình checkpoint không khớp mô hình demo.')
        self.names = checkpoint['class_names']
        assert len(self.names) == len(VI_NAMES) == 43
        self.device = torch.device('cpu')  # Small model; no local CUDA setup needed.
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        self.model = ImprovedCNN(43, cfg['dropout']).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        self.model.eval()
        self.lock = threading.Lock()
        self.epoch = checkpoint['epoch']
        with torch.inference_mode():
            self.model(torch.zeros(1, 3, 32, 32))

    def predict(self, image):
        inputs = preprocess(image).unsqueeze(0).to(self.device)
        with self.lock, torch.inference_mode():
            start = time.perf_counter()
            logits = self.model(inputs)
            if not torch.isfinite(logits).all():
                raise RuntimeError('Mô hình trả về kết quả không hợp lệ.')
            scores, ids = logits.softmax(1).topk(5, dim=1)
            milliseconds = (time.perf_counter() - start) * 1000
        top5 = [dict(class_id=int(idx), label=VI_NAMES[idx], label_en=self.names[idx], score=float(score))
                for idx, score in zip(ids[0].tolist(), scores[0].tolist())]
        return dict(prediction=top5[0], top5=top5, inference_ms=round(milliseconds, 2),
                    image=dict(width=image.width, height=image.height), model='cnn_improved', device='cpu')
