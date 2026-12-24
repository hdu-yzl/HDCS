import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import torch

from trainer import main


class TrainerTests(unittest.TestCase):
    def test_all_presets_train_and_reload_on_cpu(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            for dataset in ("ali-ccp", "ali-mama"):
                for model in ("dnn", "deepfm", "dcn"):
                    with self.subTest(dataset=dataset, model=model):
                        args = [
                            "--dataset",
                            dataset,
                            "--model",
                            model,
                            "--cuda",
                            "-1",
                            "--demo",
                            "--output",
                            tmp,
                        ]
                        main(args + ["--skip-test"])
                        root = Path(tmp) / "demo" / dataset / model / "2022"
                        first = json.loads((root / "metrics.json").read_text())
                        self.assertIn("val", first)
                        self.assertNotIn("test", first)
                        self.assertTrue((root / "fixed.pt").is_file())
                        self.assertTrue((root / "joint.pt").is_file())
                        main(args + ["--eval-only"])
                        result = json.loads((root / "metrics.json").read_text())
                        self.assertEqual(first["val"], result["val"])
                        self.assertGreater(result["test"]["macro"]["logloss"], 0)

    def test_evaluation_rejects_ignored_training_overrides(self):
        with self.assertRaisesRegex(ValueError, "threshold"):
            main(["--demo", "--cuda", "-1", "--eval-only", "--threshold", "0.3"])

    def test_fixed_mode_and_multiple_seeds(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            args = [
                "--demo",
                "--cuda",
                "-1",
                "--seeds",
                "2022",
                "2023",
                "--mode",
                "fixed",
                "--output",
                tmp,
            ]
            main(args)
            main(args + ["--eval-only"])
            for seed in ("2022", "2023"):
                out = Path(tmp) / "demo" / "ali-ccp" / "dnn" / seed
                self.assertTrue((out / "fixed.pt").exists())
                self.assertFalse((out / "joint.pt").exists())
                self.assertTrue((out / "fixed_metrics.json").exists())
