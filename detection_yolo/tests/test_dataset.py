import unittest

import nbformat
import numpy as np
import yaml

from src.split import choose_validation, near_groups
from src.train import arguments
from src.utils import DATA, ROOT, records
from src.validate import validate


class DatasetTests(unittest.TestCase):
    def test_split_seed_and_groups(self):
        thumbs = np.random.default_rng(42).integers(0, 255, (600, 6, 9))
        thumbs[1] = thumbs[599]
        groups, pairs = near_groups(thumbs)
        self.assertIn([1, 599, 0.0], pairs)
        rows = [{"annotations": []} for _ in range(600)]
        val = choose_validation(rows, groups)
        self.assertEqual(len(val), 60)
        self.assertEqual(1 in val, 599 in val)
        self.assertEqual(val, choose_validation(rows, groups))

    def test_supported_args_and_no_flips(self):
        for name, size in (("train", 960), ("train_1280", 1280)):
            config = yaml.safe_load((ROOT / f"configs/{name}.yaml").read_text())
            model, args = arguments(config)
            self.assertEqual(model, "yolo11s.pt")
            self.assertEqual(args["imgsz"], size)
            self.assertEqual((args["flipud"], args["fliplr"]), (0, 0))

    def test_notebook(self):
        notebook = nbformat.read(ROOT / "notebooks/train_colab.ipynb", as_version=4)
        nbformat.validate(notebook)
        for c in notebook.cells:
            if c.cell_type == "code":
                compile(c.source, "train_colab.ipynb", "exec")

    @unittest.skipUnless((DATA / "data.yaml").exists(), "Chạy prepare_dataset trước")
    def test_real_dataset(self):
        self.assertLess(validate(), 1e-5)
        rows = records()
        self.assertEqual(sum(len(r["annotations"]) for r in rows[:600]), 851)
        self.assertEqual(sum(len(r["annotations"]) for r in rows[600:]), 361)
        self.assertEqual(sum(not r["annotations"] for r in rows[:600]), 94)
