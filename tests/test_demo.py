"""Integration checks using the real, selected checkpoint. Run with unittest."""
import csv
import io
import unittest
import zipfile

from fastapi.testclient import TestClient
from PIL import Image

from demo.app import app
from demo.model import MAX_BYTES, PROJECT_ROOT


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = TestClient(app)
        cls.client = cls.context.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.context.__exit__(None, None, None)

    def test_frontend_and_model_ready(self):
        health = self.client.get('/api/health')
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()['model'], 'cnn_improved')
        self.assertEqual(health.json()['classes'], 43)
        self.assertEqual(self.client.get('/').status_code, 200)
        self.assertEqual(self.client.get('/static/app.js').status_code, 200)
        self.assertEqual(self.client.get('/static/style.css').status_code, 200)

    def test_real_image_matches_saved_test_prediction(self):
        sample = PROJECT_ROOT/'data/raw/gtsrb/Test/00000.png'
        if not sample.is_file():
            self.skipTest('Local GTSRB sample not available')
        response = self.client.post('/api/predict', files={'file': ('image.png', sample.read_bytes(), 'image/png')})
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(len(data['top5']), 5)
        self.assertEqual(data['prediction'], data['top5'][0])
        scores = [p['score'] for p in data['top5']]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(0 <= p <= 1 for p in scores))
        self.assertLessEqual(sum(scores), 1.000001)
        evaluation = PROJECT_ROOT/'outputs/evaluation/gtsrb_test_evaluation_20261207T073142148246Z.zip'
        if evaluation.is_file():
            with zipfile.ZipFile(evaluation) as archive:
                rows = csv.DictReader(io.StringIO(archive.read('cnn_improved/test_predictions.csv').decode()))
                expected = next(row for row in rows if row['Path'] == 'Test/00000.png')
            self.assertEqual(data['prediction']['class_id'], int(expected['PredictedClassId']))
            self.assertAlmostEqual(data['prediction']['score'], float(expected['Confidence']), places=4)

    def test_invalid_and_oversized_uploads(self):
        bad = self.client.post('/api/predict', files={'file': ('wrong.png', b'not an image', 'image/png')})
        self.assertEqual(bad.status_code, 400)
        empty = self.client.post('/api/predict', files={'file': ('empty.png', b'', 'image/png')})
        self.assertEqual(empty.status_code, 400)
        large = self.client.post('/api/predict', files={'file': ('large.png', b'0'*(MAX_BYTES+1), 'image/png')})
        self.assertEqual(large.status_code, 413)
        self.assertEqual(self.client.post('/api/predict').status_code, 422)

    def test_grayscale_and_invalid_sample(self):
        buffer = io.BytesIO()
        Image.new('L', (48, 48), 128).save(buffer, format='PNG')
        response = self.client.post('/api/predict', files={'file': ('gray.png', buffer.getvalue(), 'image/png')})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['image'], {'width': 48, 'height': 48})
        self.assertEqual(self.client.get('/api/samples/999').status_code, 404)
        for sample in self.client.get('/api/samples').json():
            self.assertEqual(self.client.get(sample['url']).status_code, 200)


if __name__ == '__main__':
    unittest.main()
