import unittest

import numpy as np

from ross import ROSS, exceptions, fit_predict
from ross.stratify import stratify


def _gaussian(n_samples, seed=0):
    return np.random.default_rng(seed).normal(size=(n_samples, 2))


class TestInputGuards(unittest.TestCase):
    def test_rejects_non_numeric_input(self):
        with self.assertRaises(exceptions.InputTypeError):
            fit_predict([['a', 'b']] * 100)

    def test_rejects_one_dimensional_input(self):
        with self.assertRaises(exceptions.InputTypeError):
            fit_predict(np.arange(100.0))

    def test_rejects_nan(self):
        data = _gaussian(100)
        data[3, 1] = np.nan
        with self.assertRaises(exceptions.InvalidInputError):
            fit_predict(data)

    def test_rejects_more_columns_than_rows(self):
        with self.assertRaises(exceptions.InvalidInputError):
            fit_predict(np.ones((5, 6)))

    def test_rejects_zero_neighbors_from_small_sample(self):
        with self.assertRaises(exceptions.NeighborhoodSizeError):
            fit_predict(_gaussian(9))

    def test_rejects_neighbors_equal_to_sample_count(self):
        with self.assertRaises(exceptions.NeighborhoodSizeError):
            ROSS(n_neighbors=50).fit(_gaussian(50))

    def test_rejects_zero_k_distance_from_duplicates(self):
        data = np.vstack([_gaussian(50), np.full((4, 2), 10.0)])
        with self.assertRaises(exceptions.DuplicatePointsError):
            ROSS(n_neighbors=3).fit(data)


class TestScoreGuards(unittest.TestCase):
    def test_rejects_mismatched_lengths(self):
        with self.assertRaises(exceptions.InvalidScoresError):
            stratify(np.ones(4), np.ones(5))

    def test_rejects_unsorted_density_scores(self):
        with self.assertRaises(exceptions.InvalidScoresError):
            stratify(np.ones(3), np.array([3.0, 1.0, 2.0]))

    def test_rejects_threshold_above_every_score(self):
        with self.assertRaises(exceptions.NoOutliersError):
            stratify(np.array([1.0, 5.0]), np.array([1.0, 2.0]))


class TestErrorHierarchy(unittest.TestCase):
    def test_errors_share_a_base_and_builtin_parents(self):
        self.assertTrue(issubclass(exceptions.InvalidInputError, ValueError))
        self.assertTrue(issubclass(exceptions.InputTypeError, TypeError))
        for error in (exceptions.InputTypeError,
                      exceptions.InvalidInputError,
                      exceptions.NeighborhoodSizeError,
                      exceptions.DuplicatePointsError,
                      exceptions.InvalidScoresError,
                      exceptions.NoOutliersError):
            with self.subTest(error=error.__name__):
                self.assertTrue(issubclass(error, exceptions.RossError))


class TestStratificationEdgeCases(unittest.TestCase):
    def test_tied_tail_is_a_single_first_stratum(self):
        inflo = np.array([1.0, 1.0, 1.0, 1.0, 5.0])
        strata = stratify(inflo, np.full(5, 2.0))
        np.testing.assert_array_equal(strata, np.ones(5))

    def test_strata_are_contiguous_from_one(self):
        inflo = np.r_[np.ones(9), 3.0]
        density_score = np.r_[np.ones(8), 2.0, 100.0]
        strata = stratify(inflo, density_score)
        np.testing.assert_array_equal(strata, np.r_[np.ones(9), 2])


if __name__ == '__main__':
    unittest.main()
