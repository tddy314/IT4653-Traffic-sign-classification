import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from src.checkpoint import copy_checked, inspect_checkpoint, resumable
from src.detect import TrafficSignDetector
from src.evaluate import evaluate, match, select_threshold


class PipelineTests(TestCase):
    def test_one_to_one_and_threshold(self):
        gt = [[0, 0, 20, 20], [30, 30, 80, 80]]
        pred = [
            {"bbox": b, "confidence": c}
            for b, c in [(gt[0], 0.8), (gt[0], 0.4), ([35, 30, 78, 80], 0.6)]
        ]
        tp, fp, fn = match(gt, pred, 0.25)
        self.assertEqual((len(tp), fp[0]["reason"], fn), (2, "duplicate", []))
        conf, _ = select_threshold({"sample": (gt, pred)})
        self.assertEqual(conf, 0.6)
        self.assertEqual(match(gt, [], 0.5), ([], [], [0, 1]))

    def test_crops_clip_to_image_and_copy(self):
        frame = np.zeros((40, 50, 3), dtype=np.uint8)
        patches = list(
            TrafficSignDetector.crops(frame, [{"bbox": [0, 0, 20, 10]}], 0.2)
        )
        self.assertEqual(patches[0].shape, (12, 24, 3))
        self.assertFalse(np.shares_memory(frame, patches[0]))

    def test_test_requires_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "metadata").mkdir()
            (base / "metadata/scenes.json").write_text("[]")
            weights = base / "best.pt"
            weights.touch()
            with self.assertRaisesRegex(ValueError, "validation"):
                evaluate(weights, base, run_test=True, output=base / "metrics")

    def test_reject_stripped_or_missing(self):
        with self.assertRaises(ValueError):
            resumable(
                {"epoch": -1, "optimizer": None, "train_args": {"epochs": 150}}, "test"
            )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "last.pt"
            with self.assertRaises(FileNotFoundError):
                inspect_checkpoint(path)
            path.write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "backup"):
                inspect_checkpoint(path)

    def test_partial_copy_preserves_old(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "src", Path(tmp) / "last.pt"
            src.write_bytes(b"next")
            dst.write_bytes(b"old")
            with (
                patch("src.checkpoint.shutil.copyfile", side_effect=OSError("full")),
                self.assertRaises(OSError),
            ):
                copy_checked(src, dst, backup=True)
            self.assertEqual(dst.read_bytes(), b"old")
            copy_checked(src, dst, backup=True)
            self.assertEqual((dst.parent / "last.backup.pt").read_bytes(), b"old")
            self.assertEqual(dst.read_bytes(), b"next")
