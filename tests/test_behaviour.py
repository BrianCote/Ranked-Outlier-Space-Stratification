import unittest

import numpy as np

from ross import model
from synthetic import DATASETS


class TestBehaviour(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {}
        for name, generate in DATASETS.items():
            data, is_outlier = generate()
            cls.cases[name] = (data, is_outlier, model.fit_predict(data))

    def test_one_label_per_row(self):
        for name, (data, _, labels) in self.cases.items():
            with self.subTest(dataset=name):
                self.assertEqual(labels.shape, (len(data),))

    def test_deterministic(self):
        for name, (data, _, labels) in self.cases.items():
            with self.subTest(dataset=name):
                np.testing.assert_array_equal(model.fit_predict(data), labels)

    @unittest.expectedFailure  # master's kNN-sum slice depends on input row order
    def test_row_permutation_permutes_labels(self):
        for name, (data, _, labels) in self.cases.items():
            with self.subTest(dataset=name):
                order = np.random.default_rng(1).permutation(len(data))
                np.testing.assert_array_equal(model.fit_predict(data[order]), labels[order])

    def test_top_stratum_holds_only_planted_outliers(self):
        for name, (_, is_outlier, labels) in self.cases.items():
            with self.subTest(dataset=name):
                self.assertTrue(is_outlier[labels == labels.max()].all())

    def test_bottom_stratum_holds_no_planted_outliers(self):
        for name, (_, is_outlier, labels) in self.cases.items():
            with self.subTest(dataset=name):
                self.assertFalse(is_outlier[labels == labels.min()].any())


if __name__ == '__main__':
    unittest.main()
