import unittest
import torch
import numpy as np

from dataloader.Dtfloader import batches, validate_rows


class RowTests(unittest.TestCase):
    def test_masks_follow_shuffled_rows_and_singleton_is_merged(self):
        data = np.array([[i, i % 2, i % 3] for i in range(9)], dtype=np.int32)
        mask = torch.arange(9)[:, None]
        seen = []
        for idx, x, y, d in batches(data, 4, "cpu", shuffle_seed=8):
            self.assertGreater(len(x), 1)
            torch.testing.assert_close(mask[idx], x)
            torch.testing.assert_close(x[:, 0] % 3, d)
            torch.testing.assert_close((x[:, 0] % 2).float(), y)
            seen.extend(x[:, 0].tolist())
        self.assertEqual(sorted(seen), list(range(9)))
        self.assertNotEqual(seen, sorted(seen))

    def test_invalid_rows(self):
        for row in [[-1, 1, 0], [10, 0, 1], [1, 2, 0], [1, 0, 3], [1, 1, 1.5]]:
            with self.assertRaises(ValueError):
                validate_rows(np.array([row]), 1, 10, 3)
