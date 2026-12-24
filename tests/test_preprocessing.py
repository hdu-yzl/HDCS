import csv
import tempfile
import unittest
from pathlib import Path

from dataloader.Dtfloader import Dataset


class PreprocessingTests(unittest.TestCase):
    def test_ali_ccp_unknown_values_share_field_default(self):
        from datatransform.Aliccp_preprocess import FIELDS, convert

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "ali-ccp"
            for split, value in (("train", 1), ("val", 2), ("test", 3)):
                with (root / f"{split}.csv").open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([*FIELDS, "click", "domain"])
                    for i in range(6):
                        writer.writerow([value] * len(FIELDS) + [i % 2, i % 3])
            convert(root, out, min_count=1)
            ds = Dataset(root, "ali-ccp")
            self.assertEqual(ds.vocab, 36)
            self.assertEqual(ds.split("train").shape, (6, 20))
            self.assertEqual(ds.split("test")[0, 0], ds.split("val")[0, 0])
            self.assertNotEqual(ds.split("train")[0, 0], ds.split("val")[0, 0])
            self.assertNotEqual(ds.split("val")[0, 1], ds.split("val")[0, 0])
