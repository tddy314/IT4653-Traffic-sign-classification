"""FastAPI API and static frontend for a local classification and video tracking demo."""
import io
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from demo.video_api import VideoJobs, router
from demo.model import Classifier, InvalidImage, MAX_BYTES, PROJECT_ROOT, decode_image

FRONTEND = Path(__file__).resolve().parent / 'static'
# Small, fixed test examples. No client-provided filesystem paths.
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


@app.get('/video', include_in_schema=False)
def video_page():
    return FileResponse(FRONTEND / 'video.html')


@app.get('/api/health')
def health():
    classifier = app.state.classifier
    return dict(status='ready', model='cnn_improved', device=str(classifier.device),
                classes=43, epoch=classifier.epoch, task='classification')


@app.post('/api/predict')
def predict(file: UploadFile = File(...)):
    try:
        content = file.file.read(MAX_BYTES + 1)
        if len(content) > MAX_BYTES:
            raise HTTPException(413, 'Ảnh vượt quá giới hạn 10 MB.')
        image = decode_image(content)
    except InvalidImage as exc:
        raise HTTPException(400, str(exc)) from exc
    finally:
        file.file.close()
    try:
        return app.state.classifier.predict(image)
    except Exception as exc:
        logging.exception('Classifier inference failed')
        raise HTTPException(500, 'Không thể phân loại ảnh. Vui lòng thử lại.') from exc


@app.get('/api/samples')
def samples():
    return [dict(id=index, url=f'/api/samples/{index}', name=f'Ảnh mẫu {index + 1}')
            for index, name in enumerate(SAMPLES) if (PROJECT_ROOT / 'data/raw/gtsrb' / name).is_file()]


@app.get('/api/samples/{sample_id}')
def sample(sample_id: int):
    if not 0 <= sample_id < len(SAMPLES):
        raise HTTPException(404, 'Không tìm thấy ảnh mẫu.')
    path = PROJECT_ROOT / 'data/raw/gtsrb' / SAMPLES[sample_id]
    if not path.is_file():
        raise HTTPException(404, 'Ảnh mẫu chưa có trên máy này.')
    with path.open('rb') as source:
        image = decode_image(source.read(MAX_BYTES + 1))
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return Response(buffer.getvalue(), media_type='image/png')
