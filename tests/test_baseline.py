import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from baseline import held_out, load, metrics, ridge


class BaselineTests(unittest.TestCase):
    def test_tag_sets_cannot_cross_the_split(self):
        x = np.array([[1, 0], [0, 1], [1, 0], [0, 0], [1, 1], [0, 1]])
        mask = held_out(x, fraction=0.5)
        self.assertTrue(mask.any() and not mask.all())
        self.assertFalse(set(map(tuple, x[mask])) & set(map(tuple, x[~mask])))
        np.testing.assert_array_equal(mask, held_out(x, fraction=0.5))

    def test_rejects_single_group(self):
        with self.assertRaises(ValueError):
            held_out(np.ones((10, 3)))

    def test_intercept_is_not_penalized(self):
        x = np.eye(4)
        np.testing.assert_allclose(ridge(x, np.full(4, 71), x), 71)

    def test_collinear_tags(self):
        x = np.array([[0.0, 0.0], [1.0, 1.0]])
        result = ridge(x, np.array([60, 90]), x)
        self.assertTrue(np.isfinite(result).all())
        self.assertGreater(result[1], result[0])

    def test_inclusive_tolerance(self):
        self.assertEqual(metrics(np.array([60, 70]), np.array([65, 64])), (5.5, 0.5))
        with self.assertRaises(ValueError):
            metrics(np.array([70]), np.array([[70]]))

    def test_bundled_data_aligns(self):
        x, y = load(Path(__file__).resolve().parents[1])
        self.assertEqual(x.shape, (11060, 437))
        self.assertEqual(y.shape, (11060,))

    def test_invalid_data(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.save(root / "input.npy", np.array([[0.0, 1.0], [1.0, 0.0]]))
            for values in (np.array([1.0]), np.array([np.nan, 2.0])):
                np.save(root / "output.npy", values)
                with self.assertRaises(ValueError):
                    load(root)
