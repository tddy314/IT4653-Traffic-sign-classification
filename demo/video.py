"""Stream a local video through YOLO11s, associate signs and export MP4 + JSON."""
import argparse
import json
import tempfile
import time
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import av
from PIL import Image, ImageDraw, ImageFont

from demo.detection import DetectorError, YoloDetector, load_detector, sign_crop
from demo.tracking import SignTracker
from detection.src.config import fine_class_to_category

FORMATS = {'.mp4': 'mov', '.mov': 'mov', '.m4v': 'mov', '.avi': 'avi',
           '.webm': 'matroska', '.mkv': 'matroska'}


class InvalidVideo(ValueError):
    pass


@lru_cache(maxsize=8)
def _font(size):
    for name in ('DejaVuSans-Bold.ttf', 'arialbd.ttf', 'Arial Bold.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def _classify(image, track, classifier, single_class):
    pred = classifier.predict(sign_crop(image, track.box))['prediction']
    # YOLO class 0 means any target sign. Only CenterNet predicts a coarse group.
    if single_class or fine_class_to_category(pred['class_id']) == track.class_id:
        track.votes[pred['class_id'], pred['label']] += pred['score'] * track.score


def _annotate(image, tracks, classifier, single_class):
    draw = ImageDraw.Draw(image)
    font = _font(max(12, round(image.height / 52)))
    records = []
    for t in tracks:
        if classifier and (not t.votes or t.hits % 5 == 0):
            _classify(image, t, classifier, single_class)
        fine_id, label = t.votes.most_common(1)[0][0] if t.votes else (None, t.label)
        records.append(dict(track_id=t.track_id, class_id=t.class_id, group=t.label,
                            fine_class_id=fine_id, label=label, confidence=t.score,
                            bbox_xyxy=t.box.round(2).tolist()))

    # Do all crops before drawing, so nearby labels never enter the CNN.
    occupied = [tuple(map(round, t.box)) for t in tracks]
    for t, record in zip(tracks, records):
        x1, y1, x2, y2 = map(round, t.box)
        draw.rectangle((x1, y1, x2, y2), outline=t.color, width=max(2, image.height // 320))
        text = f"#{t.track_id}  {record['label']}  {t.score:.0%}"
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        w, h = right - left + 12, bottom - top + 10
        x = max(0, min(x1, image.width - w))
        for y in (y1 - h, y2, y1 - 2*h, y2 + h):
            if 0 <= y <= image.height - h and all(
                    x+w <= a or x >= c or y+h <= b or y >= d for a, b, c, d in occupied):
                break
        y = max(0, min(y, image.height - h))
        occupied.append((x, y, x+w, y+h))
        draw.rounded_rectangle(occupied[-1], radius=4, fill='#112631', outline=t.color, width=2)
        draw.text((x+6-left, y+5-top), text, font=font, fill='white')
    return records


def _detect(image, detector, low):
    if isinstance(detector, YoloDetector):
        return detector.detect(image, conf_threshold=low)['detections']
    # Letterbox to the network aspect ratio, then map boxes back to source pixels.
    w, h = detector.in_w, detector.in_h
    scale = min(w / image.width, h / image.height)
    rw, rh = max(1, round(image.width * scale)), max(1, round(image.height * scale))
    x, y = (w - rw) // 2, (h - rh) // 2
    padded = Image.new('RGB', (w, h), (114, 114, 114))
    padded.paste(image.resize((rw, rh), Image.Resampling.BILINEAR), (x, y))
    result = detector.detect(padded, conf_threshold=low)
    boxes = []
    for d in result['detections']:
        a, b, c, e = d['bbox_xyxy']
        x1, x2 = [max(0, min(image.width, (v - x) * image.width / rw)) for v in (a, c)]
        y1, y2 = [max(0, min(image.height, (v - y) * image.height / rh)) for v in (b, e)]
        if x2 - x1 >= 2 and y2 - y1 >= 2:
            boxes.append({**d, 'bbox_xyxy': [x1, y1, x2, y2]})
    return boxes


def process_video(source, output_dir, detector, classifier=None, *, high=0.30, low=0.15,
                  max_gap=8, min_hits=2, progress=None, max_frames=None):
    """Write complete results only. The destination directory must be new."""
    source, output_dir = Path(source), Path(output_dir)
    fmt = FORMATS.get(source.suffix.lower())
    if not fmt:
        raise InvalidVideo('Chọn video MP4, MOV, M4V, WebM, MKV hoặc AVI.')
    if not source.is_file():
        raise InvalidVideo(f'Không tìm thấy video: {source}')
    if output_dir.exists():
        raise FileExistsError(f'Thư mục kết quả đã tồn tại: {output_dir}')
    tracker = SignTracker(high, low, max_gap, min_hits)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as directory:
        work = Path(directory)
        try:
            container = av.open(str(source), format=fmt, options={'protocol_whitelist': 'file'})
        except av.FFmpegError as exc:
            raise InvalidVideo('Không đọc được video. Kiểm tra định dạng tệp.') from exc
        with container, (work / 'tracks.json').open('w', encoding='utf-8') as log:
            if not container.streams.video:
                raise InvalidVideo('Tệp không có luồng hình ảnh.')
            stream = container.streams.video[0]
            fps = stream.average_rate or stream.guessed_rate or Fraction(25)
            pixels = stream.codec_context.width * stream.codec_context.height
            if not 0 < fps <= 240 or not 0 < pixels <= 4096 * 2160:
                raise InvalidVideo('Độ phân giải hoặc tốc độ khung hình không được hỗ trợ.')
            if max_frames and stream.frames > max_frames:
                raise InvalidVideo(f'Video vượt quá {max_frames} khung hình. Hãy dùng CLI.')
            log.write('{"frames":[')
            count = 0
            with av.open(str(work / 'tracked.mp4'), 'w', options={'movflags': 'faststart'}) as out:
                video = out.add_stream('libx264', rate=fps, options={'crf': '19', 'preset': 'veryfast'})
                video.codec_context.pix_fmt = 'yuv420p'
                for frame in container.decode(stream):
                    if max_frames and count >= max_frames:
                        raise InvalidVideo(f'Video vượt quá {max_frames} khung hình. Hãy dùng CLI.')
                    if frame.width * frame.height > 4096 * 2160:
                        raise InvalidVideo('Khung hình quá lớn.')
                    image = frame.to_image()
                    rotation = getattr(frame, 'rotation', 0)
                    if rotation:
                        image = image.rotate(rotation, expand=True)
                    if count == 0:
                        width, height = image.size
                        output_size = (width + width % 2, height + height % 2)
                        video.codec_context.width, video.codec_context.height = output_size
                    if image.size != (width, height):
                        raise InvalidVideo('Video thay đổi độ phân giải giữa chừng.')
                    tracks = tracker.update(_detect(image, detector, low))
                    records = _annotate(image, tracks, classifier, isinstance(detector, YoloDetector))
                    if count:
                        log.write(',\n')
                    json.dump(dict(frame=count, time_s=round(float(count / fps), 6), tracks=records),
                              log, ensure_ascii=False)
                    if image.size != output_size:
                        image = image.crop((0, 0, *output_size))
                    encoded = av.VideoFrame.from_image(image)
                    encoded.pts, encoded.time_base = count, 1 / fps
                    out.mux(video.encode(encoded))
                    count += 1
                    if progress:
                        progress(count, stream.frames, tracker.total_confirmed)
                if not count:
                    raise InvalidVideo('Video không chứa khung hình đọc được.')
                out.mux(video.encode())
            summary = dict(frames=count, fps=float(fps), width=width, height=height,
                           track_count=tracker.total_confirmed, epoch=detector.epoch,
                           model=getattr(detector, 'name', type(detector).__name__),
                           device=str(getattr(detector, 'device', 'cpu')),
                           high=high, low=low, min_hits=min_hits, max_gap=max_gap,
                           elapsed_s=round(time.perf_counter() - start, 2))
            log.write('],"summary":')
            json.dump(summary, log)
            log.write('}\n')
        work.rename(output_dir)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--detector', choices=('yolo', 'centernet'))
    parser.add_argument('--high', type=float, default=0.30)
    parser.add_argument('--low', type=float, default=0.15)
    parser.add_argument('--max-gap', type=int, default=8)
    parser.add_argument('--min-hits', type=int, default=2)
    parser.add_argument('--classify', action='store_true', help='Read 43 sign types with the GTSRB CNN')
    args = parser.parse_args()
    output = args.output_dir or args.source.with_name(args.source.stem + '_tracked')
    classifier = None
    if args.classify:
        from demo.model import Classifier
        classifier = Classifier()

    def report(done, total, ids):
        if done == 1 or done % 10 == 0:
            print(f"\r{done}/{total or '?'} khung hình · {ids} ID", end='', flush=True)

    try:
        summary = process_video(args.source, output, load_detector(args.checkpoint, args.detector), classifier,
                                high=args.high, low=args.low, max_gap=args.max_gap,
                                min_hits=args.min_hits, progress=report)
    except (DetectorError, ValueError, OSError, av.FFmpegError) as exc:
        parser.error(str(exc))
    print(f"\n{summary['frames']} khung hình · {summary['track_count']} ID · {output}")


if __name__ == '__main__':
    main()
