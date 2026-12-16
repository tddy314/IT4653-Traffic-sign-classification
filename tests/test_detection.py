"""Detector integration for full scenes, CNN recognition and existing video jobs."""
import io
import os
import unittest
from unittest.mock import patch

import av
from fastapi.testclient import TestClient
from PIL import Image

from demo.app import app
from demo.detection import DetectorError, YOLO_CHECKPOINT, YoloDetector, load_detector
from demo.tracking import SignTracker
from demo.video import _annotate, _detect

SCENE = YOLO_CHECKPOINT.parent / 'dataset/images/val/00425.png'


class DetectionTests(unittest.TestCase):
    def test_yolo_uses_native_coordinates_bgr_and_low_threshold(self):
        with patch('detection_yolo.src.detect.TrafficSignDetector') as network:
            network.return_value.args = {'device': 'cpu', 'iou': .6}
            network.return_value.detect.return_value = [
                dict(bbox=[12, 16, 50, 60], confidence=.75, class_id=0)]
            detector = YoloDetector('test.pt')
            image = Image.new('RGB', (160, 80), (255, 40, 10))
            detections = _detect(image, detector, .12)
            args, kwargs = network.return_value.detect.call_args
            self.assertEqual(args[0].shape, (80, 160, 3))
            self.assertEqual(args[0][0, 0].tolist(), [10, 40, 255])
            self.assertEqual(kwargs['conf_threshold'], .12)
            self.assertEqual(detections[0]['bbox_xyxy'], [12, 16, 50, 60])
            self.assertEqual(detections[0]['label_en'], 'traffic_sign')

    def test_cnn_non_prohibitory_class_only_filtered_for_centernet(self):
        detection = dict(class_id=0, label='Biển báo', color='#00D6AF',
                         bbox_xyxy=[12, 16, 50, 60], confidence=.75)
        class CNN:
            def predict(self, image):
                return {'prediction': dict(class_id=14, label='Dừng lại', score=.9)}

        for single, expected in [(True, 14), (False, None)]:
            tracks = SignTracker(min_hits=1).update([detection])
            record, = _annotate(Image.new('RGB', (160, 80)), tracks, CNN(), single)
            self.assertEqual(record['class_id'], 0)
            self.assertEqual(record['fine_class_id'], expected)

    def test_missing_checkpoint_does_not_fall_back(self):
        with self.assertRaisesRegex(DetectorError, 'best.pt'):
            load_detector('missing-checkpoint.pt', backend='yolo')

    @unittest.skipUnless(YOLO_CHECKPOINT.is_file() and SCENE.is_file(), 'Local YOLO weights and scene required')
    @patch.dict(os.environ, {'GTSDB_CHECKPOINT': str(YOLO_CHECKPOINT), 'SIGNLAB_DETECTOR': 'yolo'})
    def test_real_model_shared_by_image_and_video(self):
        with TestClient(app) as client:
            self.assertEqual(client.get('/detect').status_code, 200)
            self.assertEqual(client.get('/api/detector').json()['model'], 'YOLO11s')
            detector = app.state.videos.detector
            files = {'file': ('scene.png', SCENE.read_bytes(), 'image/png')}
            result = client.post('/api/detect', files=files).json()
            self.assertEqual(result['image'], {'width': 1360, 'height': 800})
            self.assertGreater(result['num_detections'], 0)
            for d in result['detections']:
                self.assertEqual(d['class_id'], 0)
                self.assertIn(d['classification']['class_id'], range(43))
                self.assertTrue(0.30 <= d['confidence'] <= 1)
                x1, y1, x2, y2 = d['bbox_xyxy']
                self.assertTrue(0 <= x1 < x2 <= 1360 and 0 <= y1 < y2 <= 800)
            empty = client.post('/api/detect?conf=1', files=files).json()
            self.assertEqual(empty['detections'], [])
            self.assertEqual(client.post('/api/detect?conf=2', files=files).status_code, 422)
            self.assertEqual(client.post('/api/detect', files={'file': ('x.png', b'bad')}).status_code, 400)

            self.assertEqual(client.post('/api/predict', files={'file': ('x.png', b'bad')}).status_code, 400)

            clip = io.BytesIO()
            with Image.open(SCENE) as img, av.open(clip, 'w', format='mp4') as out:
                stream = out.add_stream('libx264', rate=25)
                stream.codec_context.width, stream.codec_context.height = img.size
                for _ in range(3):
                    out.mux(stream.encode(av.VideoFrame.from_image(img)))
                out.mux(stream.encode())
            job = client.post('/api/videos?classify=false', files={'file': ('clip.mp4', clip.getvalue())})
            path = '/api/videos/' + job.json()['id']
            status = client.get(path).json()
            self.assertEqual(status['status'], 'done', status)
            self.assertEqual(status['model'], 'YOLO11s')
            self.assertIsNone(status['epoch'])
            frames = client.get(path+'/tracks.json').json()['frames']
            self.assertTrue(frames[1]['tracks'])
            self.assertEqual([t['track_id'] for t in frames[1]['tracks']],
                             [t['track_id'] for t in frames[2]['tracks']])
            for track in frames[1]['tracks']:
                self.assertEqual(track['label'], 'Biển báo')
                self.assertIsNone(track['fine_class_id'])
            self.assertIs(detector, app.state.videos.detector)
