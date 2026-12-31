"""Regenerate characterization fixtures from the current model.
Run only for a deliberate change in output."""
from pathlib import Path

import numpy as np

from ross import model
from synthetic import DATASETS

FIXTURE_DIR = Path(__file__).parent / 'fixtures'


def main():
    FIXTURE_DIR.mkdir(exist_ok=True)
    for name, generate in DATASETS.items():
        data, _ = generate()
        labels = model.fit_predict(data)
        np.save(FIXTURE_DIR / f'{name}.npy', labels)
        print(name, np.unique(labels, return_counts=True))


if __name__ == '__main__':
    main()
