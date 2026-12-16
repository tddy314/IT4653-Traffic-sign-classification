"""Offline tracking checks, including video round-trip with deterministic detections."""
import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import av
from fastapi.testclient import TestClient
from PIL import Image

from demo.app import app
from demo.tracking import SignTracker
from demo.video import InvalidVideo, process_video


def sign(x, score=0.7, group=0):
    return dict(class_id=group, label='Biển cấm', color='#E63946',
                bbox_xyxy=[x, 20, x+20, 40], confidence=score)


class TrackingTests(unittest.TestCase):
    def test_confirmation_and_weak_recovery(self):
        tracker = SignTracker()
        self.assertFalse(tracker.update([sign(10, .18)]))
        self.assertFalse(tracker.update([sign(10)]))
        self.assertFalse(tracker.update([sign(10, .18)]))
        self.assertFalse(tracker.update([sign(10)]))
        track, = tracker.update([sign(12)])
        rescued, = tracker.update([sign(14, .16), sign(80, .17)])
        self.assertEqual(track.track_id, rescued.track_id)
        self.assertEqual(tracker.total_confirmed, 1)
        self.assertFalse(tracker.update([sign(16, .10)]))

    def test_order_crossing_and_class_gate(self):
        tracker = SignTracker(min_hits=1)
        for x in (10, 20, 30, 40, 50, 60):
            detections = [sign(x), sign(75-x)]
            a, b = tracker.update(detections[::-1] if x % 20 == 0 else detections)
            self.assertEqual([a.track_id, b.track_id], [1, 2])
            self.assertAlmostEqual(a.box[0], x, delta=2)
            self.assertAlmostEqual(b.box[0], 75-x, delta=2)
        new, = tracker.update([sign(70, group=2)])
        self.assertEqual(new.track_id, 3)

    def test_gap_expiry_and_spatial_gate(self):
        tracker = SignTracker(max_gap=2, min_hits=1)
        tracker.update([sign(10)])
        self.assertEqual(tracker.update([]), [])
        tracker.update([])
        self.assertEqual(tracker.update([sign(10)])[0].track_id, 1)
        for _ in range(3):
            tracker.update([])
        self.assertEqual(tracker.update([sign(10)])[0].track_id, 2)
        self.assertEqual(tracker.update([sign(120)])[0].track_id, 3)
        self.assertEqual(tracker.total_confirmed, 3)

    def test_thresholds(self):
        with self.assertRaises(ValueError):
            SignTracker(low=.4, high=.3)


class FakeDetector:
    epoch, in_w, in_h = 38, 160, 100

    def detect(self, frame, conf_threshold):
        assert frame.size == (160, 100)
        return {'detections': [sign(40), sign(4, .2)]}


class VideoTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / 'test.mp4'
        with av.open(str(self.source), 'w') as out:
            video = out.add_stream('libx264', rate=Fraction(30000, 1001))
            video.codec_context.width, video.codec_context.height = 200, 200
            for _ in range(5):
                out.mux(video.encode(av.VideoFrame.from_image(Image.new('RGB', (200, 200)))))
            out.mux(video.encode())

    def test_video_round_trip_and_letterbox(self):
        folder = self.root / 'out'
        result = process_video(self.source, folder, FakeDetector())
        self.assertEqual(result['frames'], 5)
        self.assertEqual(result['track_count'], 1)
        frames = json.loads((folder / 'tracks.json').read_text())['frames']
        self.assertEqual(frames[0]['tracks'], [])
        for frame in frames[1:]:
            track, = frame['tracks']
            self.assertEqual(track['track_id'], 1)
            self.assertEqual(track['bbox_xyxy'], [20, 40, 60, 80])
        with av.open(str(folder / 'tracked.mp4')) as video:
            self.assertAlmostEqual(float(video.streams.video[0].average_rate), 30000/1001)
            self.assertEqual(len(list(video.decode(video=0))), 5)
        with self.assertRaises(FileExistsError):
            process_video(self.source, folder, FakeDetector())
        with self.assertRaises(InvalidVideo):
            process_video(self.source, self.root / 'limit', FakeDetector(), max_frames=1)
        self.assertFalse((self.root / 'limit').exists())

    def test_web_video_job(self):
        with TestClient(app) as client:
            app.state.videos.detector = FakeDetector()
            self.assertEqual(client.get('/video').status_code, 200)
            self.assertEqual(client.get('/static/video.js').status_code, 200)
            def upload(name, data):
                return client.post('/api/videos?classify=false', files={'file': (name, data)})
            self.assertEqual(upload('bad.txt', b'?').status_code, 400)
            bad = upload('bad.mp4', b'not a video')
            self.assertEqual(client.get('/api/videos/' + bad.json()['id']).json()['status'], 'error')
            job = upload('test.mp4', self.source.read_bytes())
            self.assertEqual(job.status_code, 202)
            url = '/api/videos/' + job.json()['id']
            self.assertEqual(client.get(url).json()['status'], 'done')
            self.assertEqual(client.get(url+'/tracks.json').json()['summary']['track_count'], 1)
            self.assertEqual(client.get(url+'/tracked.mp4', headers={'Range':'bytes=0-10'}).status_code, 206)
            self.assertEqual(client.get(url+'/source.mp4').status_code, 404)
            self.assertEqual(client.get('/api/videos/not-found').status_code, 404)

if __name__ == '__main__':
    unittest.main()
