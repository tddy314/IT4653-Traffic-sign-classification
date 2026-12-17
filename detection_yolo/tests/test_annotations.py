import hashlib
import unittest

import cv2
import numpy as np

from src.prepare_dataset import file_map, parse_gt, verify_full
from src.utils import ROOT, from_yolo, to_yolo


class AnnotationTests(unittest.TestCase):
    def test_one_based_inclusive(self):
        annotations, _ = parse_gt("00000.ppm;1;1;1360;800;42")
        self.assertEqual(annotations[0], [{"box": [0, 0, 1360, 800], "class_id": 42}])
        self.assertEqual(to_yolo(annotations[0][0]["box"]), (0.5, 0.5, 1, 1))
        self.assertEqual(parse_gt("00000.ppm;1;1;1;1;0")[0][0][0]["box"], [0, 0, 1, 1])

    def test_roundtrip(self):
        for box in [
            [0, 0, 11, 23],
            [774 - 1, 411 - 1, 815, 446],
            [1359, 799, 1360, 800],
        ]:
            line = "0 " + " ".join(f"{v:.10f}" for v in to_yolo(box))
            np.testing.assert_allclose(from_yolo(line), box, atol=1e-6, rtol=0)

    def test_reject_bad_yolo(self):
        for line in ("1 .5 .5 1 1", "0 .1 .1 1 1", "0 nan .5 1 1", "0 .4 .4 .2 0", ""):
            with self.subTest(line=line), self.assertRaises(ValueError):
                from_yolo(line)

    def test_reject_wrong_ids_boxes_and_classes(self):
        for line in (
            "1.ppm;1;1;2;2;0",
            "00900.ppm;1;1;2;2;0",
            "00001.ppm;1;1;2;2;43",
            "00001.ppm;0;1;2;2;1",
            "00001.ppm;1;1;1361;4;0",
            "00001.ppm;9;1;8;1;0",
            "00001.ppm;2;4;5;3;30",
            "00001.ppm;1;1;2;2;-1",
            "broken",
        ):
            with self.subTest(row=line), self.assertRaisesRegex(ValueError, "dòng 1"):
                parse_gt(line)

    def test_wrong_scope_and_absent_image(self):
        with self.assertRaises(ValueError):
            verify_full("00000.ppm;1;1;2;2;0")
        with self.assertRaises(ValueError):
            file_map(["00000.ppm", "00/00001.ppm"], 2)
        with self.assertRaises(ValueError):
            file_map(["00000.ppm", "00000.ppm"], 1)

    def test_duplicate_and_conflict(self):
        line = "00001.ppm;12;23;34;45;6"
        annotations, dupes = parse_gt(line + "\n" + line)
        self.assertEqual((len(annotations[1]), dupes[0]["line"]), (1, 2))
        with self.assertRaises(ValueError):
            parse_gt(line + "\n" + line[:-1] + "8")

    @unittest.skipUnless(
        (ROOT / "data_gtsdb/gt.txt").is_file(), "Cần ảnh crop train gốc"
    )
    def test_pixel_convention_against_original_crops(self):
        p = ROOT / "data_gtsdb"

        def digest(im):
            return hashlib.sha256(im.tobytes()).digest()

        crops = {
            (int(f.parent.name), digest(cv2.imread(str(f)))) for f in p.glob("*/*.ppm")
        }
        annotations, dupes = parse_gt((p / "gt.txt").read_text(), 600)
        self.assertEqual(len(dupes), 1)
        for i, items in annotations.items():
            image = cv2.imread(str(p / f"{i:05}.ppm"))
            for a in items:
                x, y, r, b = a["box"]
                self.assertIn(
                    (a["class_id"], digest(image[y:b, x:r])), crops, f"Ảnh {i}"
                )
