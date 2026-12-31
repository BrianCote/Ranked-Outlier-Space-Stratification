from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path(__file__).parent / 'data'
SCENARIOS = ('varying_density', 'connected', 'masking', 'swamping')


def real_datasets():
    """Yield (name, X, y) for each downloaded ADBench .npz file, with X
    standardized."""
    for path in sorted(DATA_DIR.glob('*.npz')):
        arrays = np.load(path, allow_pickle=False)
        data = StandardScaler().fit_transform(arrays['X'].astype(float))
        yield path.stem.split('_', 1)[1], data, arrays['y'].astype(bool)


def synthetic_datasets(seeds=range(10), noise_dims=(0, 8)):
    """Yield (name, X, y) for every scenario, seed and noise setting, with X
    standardized."""
    for scenario in SCENARIOS:
        for n_noise in noise_dims:
            for seed in seeds:
                data, labels = make_scenario(scenario, seed, n_noise)
                name = f'{scenario}+{n_noise}noise/s{seed}'
                yield name, StandardScaler().fit_transform(data), labels


def make_scenario(scenario, seed, n_noise=0, n_features=2):
    """Return (X, y) for one synthetic scenario; y marks planted
    outliers."""
    rng = np.random.default_rng(seed)
    clusters, outliers = _SCENARIO_BUILDERS[scenario](rng, n_features)
    inliers = np.vstack(clusters)
    data = np.vstack([inliers, outliers])
    if n_noise:
        data = np.hstack([data, rng.normal(size=(len(data), n_noise))])
    labels = np.r_[np.zeros(len(inliers), bool), np.ones(len(outliers), bool)]
    order = rng.permutation(len(data))
    return data[order], labels[order]


def gaussian_with_outliers(n_samples, n_features, seed, outlier_share=0.01):
    """Return a standard Gaussian blob with uniformly scattered outliers,
    for scaling runs."""
    rng = np.random.default_rng(seed)
    n_outliers = max(1, int(n_samples * outlier_share))
    inliers = rng.normal(size=(n_samples - n_outliers, n_features))
    outliers = rng.uniform(-8, 8, size=(n_outliers, n_features))
    return np.vstack([inliers, outliers])


def _far_uniform(rng, n_points, centers, scales, margin=4.0):
    centers, scales = np.asarray(centers), np.asarray(scales)
    spread = 6 * scales.max()
    low, high = centers.min() - spread, centers.max() + spread
    points = []
    while len(points) < n_points:
        candidate = rng.uniform(low, high, size=centers.shape[1])
        distances = np.linalg.norm(centers - candidate, axis=1)
        if (distances > margin * scales).all():
            points.append(candidate)
    return np.array(points)


def _varying_density(rng, n_features):
    centers = np.array([np.zeros(n_features), np.full(n_features, 6.0)])
    scales = [0.3, 1.0]
    clusters = [rng.normal(centers[0], scales[0], (600, n_features)),
                rng.normal(centers[1], scales[1], (300, n_features))]
    return clusters, _far_uniform(rng, 40, centers, scales)


def _connected(rng, n_features):
    offset = np.zeros(n_features)
    offset[0] = 2.5
    centers = np.array([np.zeros(n_features), offset])
    clusters = [rng.normal(center, 0.7, (450, n_features))
                for center in centers]
    return clusters, _far_uniform(rng, 40, centers, [0.7, 0.7])


def _masking(rng, n_features):
    centers = np.array([np.zeros(n_features)])
    clusters = [rng.normal(0.0, 1.0, (900, n_features))]
    clump = rng.normal(7.0, 0.15, (25, n_features))
    scattered = _far_uniform(rng, 15, centers, [1.0])
    return clusters, np.vstack([clump, scattered])


def _swamping(rng, n_features):
    clusters = [rng.normal(0.0, 1.0, (900, n_features))]
    directions = rng.normal(size=(40, n_features))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    radii = rng.uniform(4.0, 5.0, size=(40, 1))
    return clusters, directions * radii


_SCENARIO_BUILDERS = {
    'varying_density': _varying_density,
    'connected': _connected,
    'masking': _masking,
    'swamping': _swamping,
}
