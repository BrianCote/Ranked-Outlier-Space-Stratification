import unittest

import numpy as np
from sklearn.base import clone

from ross import ROSS, exceptions, fit_predict
from ross.estimator import resolve_n_neighbors
from synthetic import varying_density


class TestResolveNeighbors(unittest.TestCase):
    def test_accepted_forms(self):
        cases = {5: 5, np.int64(7): 7, 0.05: 50, 'sqrt': 32, 'log': 10}
        for n_neighbors, expected in cases.items():
            with self.subTest(n_neighbors=n_neighbors):
                self.assertEqual(
                    resolve_n_neighbors(n_neighbors, 1000), expected)

    def test_rejected_types(self):
        for n_neighbors in (True, 'median', 1.5, None):
            with self.subTest(n_neighbors=n_neighbors):
                with self.assertRaises(exceptions.InputTypeError):
                    resolve_n_neighbors(n_neighbors, 1000)

    def test_rejected_sizes(self):
        for n_neighbors in (0, 1000, 0.0001):
            with self.subTest(n_neighbors=n_neighbors):
                with self.assertRaises(exceptions.NeighborhoodSizeError):
                    resolve_n_neighbors(n_neighbors, 1000)


class TestEstimator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.is_outlier = varying_density()
        cls.fitted = ROSS().fit(cls.data)

    def test_fitted_attributes(self):
        n_samples = len(self.data)
        self.assertEqual(self.fitted.n_neighbors_, 20)
        self.assertEqual(self.fitted.n_features_in_, 2)
        for name in ('strata_', 'inflo_', 'density_score_'):
            with self.subTest(attribute=name):
                self.assertEqual(
                    getattr(self.fitted, name).shape, (n_samples,))

    def test_density_score_orders_strata(self):
        order = np.argsort(self.fitted.density_score_, kind='stable')
        self.assertTrue((np.diff(self.fitted.strata_[order]) >= 0).all())

    def test_wrapper_matches_estimator(self):
        np.testing.assert_array_equal(
            fit_predict(self.data), self.fitted.strata_)

    def test_list_input_matches_array_input(self):
        np.testing.assert_array_equal(
            ROSS().fit_predict(self.data.tolist()), self.fitted.strata_)

    def test_clone_keeps_parameters(self):
        estimator = ROSS(n_neighbors='sqrt', n_jobs=2)
        self.assertEqual(clone(estimator).get_params(),
                         estimator.get_params())

    def test_custom_neighbors_changes_k(self):
        self.assertEqual(ROSS(n_neighbors='sqrt').fit(self.data)
                         .n_neighbors_, 20)
        self.assertEqual(ROSS(n_neighbors=10).fit(self.data)
                         .n_neighbors_, 10)


if __name__ == '__main__':
    unittest.main()
