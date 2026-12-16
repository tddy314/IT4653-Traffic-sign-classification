"""FastAPI API and static frontend for a local classification and video tracking demo."""
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from demo.detection import DetectorError
from demo.video_api import VideoJobs, router
from demo.model import Classifier, InvalidImage, MAX_BYTES, PROJECT_ROOT, decode_image

FRONTEND = Path(__file__).resolve().parent / 'static'
# Small, fixed test examples. No client-provided filesystem paths.
SCENES = ['00425.png', '00507.png', '00115.png', '00003.png']
SAMPLES = ['Test/00000.png', 'Test/00001.png', 'Test/00002.png', 'Test/00003.png']


@asynccontextmanager
async def lifespan(app):
    app.state.classifier = Classifier()
    with TemporaryDirectory(prefix="signlab-") as root:
        app.state.videos = VideoJobs(root, app.state.classifier)
        yield


app = FastAPI(title='SignLab', lifespan=lifespan)
app.include_router(router)
app.mount('/static', StaticFiles(directory=FRONTEND), name='static')


@app.get('/', include_in_schema=False)
def index():
    return FileResponse(FRONTEND / 'index.html')


@app.get('/detect', include_in_schema=False)
def detection_page():
    return FileResponse(FRONTEND / 'detect.html')


@app.get('/video', include_in_schema=False)
def video_page():
    return FileResponse(FRONTEND / 'video.html')


@app.get('/api/health')
def health():
    classifier = app.state.classifier
    return dict(status='ready', model='cnn_improved', device=str(classifier.device),
                classes=43, epoch=classifier.epoch, task='classification')


def uploaded_image(file):
    try:
        content = file.file.read(MAX_BYTES + 1)
        if len(content) > MAX_BYTES:
            raise HTTPException(413, 'Ảnh vượt quá giới hạn 10 MB.')
        return decode_image(content)
    except InvalidImage as exc:
        raise HTTPException(400, str(exc)) from exc
    finally:
        file.file.close()


@app.post('/api/predict')
def predict(file: UploadFile = File(...)):
    image = uploaded_image(file)
    try:
        return app.state.classifier.predict(image)
    except Exception as exc:
        logging.exception('Classifier inference failed')
        raise HTTPException(500, 'Không thể phân loại ảnh. Vui lòng thử lại.') from exc


def get_detector():
    try:
        return app.state.videos.get_detector()
    except DetectorError as exc:
        logging.exception('Detector unavailable')
        raise HTTPException(503, str(exc)) from exc


@app.get('/api/detector')
def detector_info():
    detector = get_detector()
    return dict(model=detector.name, device=str(detector.device), epoch=detector.epoch)


@app.post('/api/detect')
def detect(file: UploadFile = File(...), classify: bool = True,
           conf: float = Query(0.30, ge=0.01, le=1.0)):
    image = uploaded_image(file)
    detector = get_detector()
    try:
        return detector.detect(image, conf_threshold=conf,
                               classifier=app.state.classifier if classify else None)
    except Exception as exc:
        logging.exception('Detection failed')
        raise HTTPException(500, 'Không thể phát hiện biển báo trên ảnh này.') from exc


def sample_files(scene):
    if scene:
        return PROJECT_ROOT / 'detection_yolo/dataset/images/val', SCENES
    return PROJECT_ROOT / 'data/raw/gtsrb', SAMPLES


@app.get('/api/samples')
def samples(scene: bool = False):
    root, names = sample_files(scene)
    suffix = '?scene=true' if scene else ''
    return [dict(id=index, url=f'/api/samples/{index}{suffix}', name=name)
            for index, name in enumerate(names) if (root / name).is_file()]


@app.get('/api/samples/{sample_id}')
def sample(sample_id: int, scene: bool = False):
    root, names = sample_files(scene)
    if not 0 <= sample_id < len(names):
        raise HTTPException(404, 'Ảnh mẫu không hợp lệ.')
    path = root / names[sample_id]
    if not path.is_file():
        raise HTTPException(404, 'Ảnh mẫu chưa có trên máy này.')
    return FileResponse(path, media_type='image/png')
