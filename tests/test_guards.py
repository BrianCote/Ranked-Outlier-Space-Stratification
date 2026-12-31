import unittest

import numpy as np

from ross import model


def _gaussian(n_samples, seed=0):
    return np.random.default_rng(seed).normal(size=(n_samples, 2))


class TestInputGuards(unittest.TestCase):
    def test_rejects_non_array_input(self):
        with self.assertRaises(TypeError):
            model.fit_predict(_gaussian(100).tolist())

    def test_rejects_nan(self):
        data = _gaussian(100)
        data[3, 1] = np.nan
        with self.assertRaises(ValueError):
            model.fit_predict(data)

    def test_rejects_zero_neighbors_from_small_sample(self):
        with self.assertRaises(ValueError):
            model.fit_predict(_gaussian(9))

    def test_rejects_neighbors_equal_to_sample_count(self):
        with self.assertRaises(ValueError):
            model.InfluenceSpace(n_neighbors=50).run(_gaussian(50))

    def test_rejects_zero_k_distance_from_duplicates(self):
        data = np.vstack([_gaussian(50), np.full((4, 2), 10.0)])
        with np.errstate(divide='ignore'), self.assertRaises(ValueError):
            model.InfluenceSpace(n_neighbors=3).run(data)


class TestStratificationEdgeCases(unittest.TestCase):
    def test_tied_tail_ends_stratification(self):
        inflo_scores = np.array([1.0, 1.0, 1.0, 1.0, 5.0])
        density_scores = np.full(5, 2.0)
        labels = model.Model().run(inflo_scores, density_scores)
        self.assertEqual(labels.shape, (5,))


if __name__ == '__main__':
    unittest.main()
