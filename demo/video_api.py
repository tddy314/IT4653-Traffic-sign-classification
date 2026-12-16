"""Local single-worker video jobs. Inputs are removed after processing."""
import logging
import shutil
import threading
from pathlib import Path
from uuid import uuid4

import av
from fastapi import APIRouter, BackgroundTasks, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from demo.video import FORMATS, InvalidVideo, load_detector, process_video

router = APIRouter(prefix='/api/videos')
MAX_UPLOAD = 200 * 1024 * 1024
MAX_FRAMES = 3600


class Cancelled(Exception):
    pass


class VideoJobs:
    def __init__(self, root, classifier):
        self.root = Path(root)
        self.classifier = classifier
        self.detector = None
        self.busy = threading.Lock()
        self.cancellations = {}
        self.jobs = {}

    def submit(self, file, background, classify):
        suffix = Path(file.filename or '').suffix.lower()
        if suffix not in FORMATS:
            raise HTTPException(400, 'Định dạng video không được hỗ trợ.')
        if not self.busy.acquire(blocking=False):
            raise HTTPException(409, 'Đang xử lý một video khác. Hãy thử lại sau.')
        job_id = uuid4().hex
        source = self.root / (job_id + suffix)
        try:
            with source.open('wb') as target:
                while chunk := file.file.read(1024 * 1024):
                    if target.tell() + len(chunk) > MAX_UPLOAD:
                        raise HTTPException(413, 'Video vượt quá 200 MB.')
                    target.write(chunk)
                if not target.tell():
                    raise HTTPException(400, 'Video trống.')
            while len(self.jobs) >= 5:
                old = next(iter(self.jobs))
                del self.jobs[old]
                shutil.rmtree(self.root / old, ignore_errors=True)
            self.cancellations[job_id] = threading.Event()
            self.jobs[job_id] = dict(status='running', frames=0, total=0, track_count=0)
            background.add_task(self.run, job_id, source, classify)
        except Exception:
            self.cancellations.pop(job_id, None)
            self.jobs.pop(job_id, None)
            self.busy.release()
            source.unlink(missing_ok=True)
            raise
        return job_id

    def run(self, job_id, source, classify):
        def progress(frames, total, ids):
            if self.cancellations[job_id].is_set():
                raise Cancelled
            self.jobs[job_id] = dict(status='running', frames=frames, total=total, track_count=ids)

        try:
            if self.detector is None:
                self.detector = load_detector()
            summary = process_video(source, self.root / job_id, self.detector,
                                    self.classifier if classify else None,
                                    progress=progress, max_frames=MAX_FRAMES)
            self.jobs[job_id] = dict(status='done', **summary)
        except Cancelled:
            self.jobs[job_id] = dict(status='cancelled')
        except InvalidVideo as exc:
            self.jobs[job_id] = dict(status='error', detail=str(exc))
        except FileNotFoundError:
            self.jobs[job_id] = dict(status='error', detail='Thiếu checkpoint. Kiểm tra GTSDB_CHECKPOINT.')
        except av.FFmpegError:
            logging.exception('Video codec error')
            self.jobs[job_id] = dict(status='error', detail='Không giải mã hoặc xuất được video.')
        except Exception:
            logging.exception('Tracking failed')
            self.jobs[job_id] = dict(status='error', detail='Xử lý thất bại. Xem nhật ký server.')
        finally:
            self.cancellations.pop(job_id, None)
            self.busy.release()
            source.unlink(missing_ok=True)

    def status(self, job_id):
        result = self.jobs.get(job_id)
        if result is None:
            raise HTTPException(404, 'Kết quả không còn trên máy chủ.')
        return result


@router.post('', status_code=202)
def submit(request: Request, file: UploadFile, background: BackgroundTasks, classify: bool = True):
    return {'id': request.app.state.videos.submit(file, background, classify)}


@router.get('/{job_id}')
def status(request: Request, job_id: str):
    return request.app.state.videos.status(job_id)


@router.delete('/{job_id}')
def cancel(request: Request, job_id: str):
    videos = request.app.state.videos
    videos.status(job_id)
    signal = videos.cancellations.get(job_id)
    if signal:
        signal.set()
    return {'id': job_id}


@router.get('/{job_id}/{filename}')
def result(request: Request, job_id: str, filename: str):
    videos = request.app.state.videos
    if videos.status(job_id)['status'] != 'done' or filename not in ('tracked.mp4', 'tracks.json'):
        raise HTTPException(404, 'Chưa có tệp kết quả.')
    return FileResponse(videos.root / job_id / filename)
