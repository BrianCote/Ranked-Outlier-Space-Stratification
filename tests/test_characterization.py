import unittest
from pathlib import Path

import numpy as np

from ross import model
from synthetic import DATASETS

FIXTURE_DIR = Path(__file__).parent / 'fixtures'


class TestCharacterization(unittest.TestCase):
    def test_labels_match_frozen_fixtures(self):
        for name, generate in DATASETS.items():
            with self.subTest(dataset=name):
                data, _ = generate()
                expected = np.load(FIXTURE_DIR / f'{name}.npy')
                np.testing.assert_array_equal(
                    model.fit_predict(data), expected)


if __name__ == '__main__':
    unittest.main()
