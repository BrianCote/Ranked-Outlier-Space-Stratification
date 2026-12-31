# Ranked Outlier Space Stratification (R.O.S.S.)

R.O.S.S. takes a float-valued N×M array and labels every row with a stratum
of outlierness: 1 is the most inlying layer, and the highest label is the most
outlying. The number of strata, and with it the share of outliers, is
estimated from the data itself rather than set by a contamination rate. The
method is fully deterministic: there is no random seed.

It was designed with three classic outlier-detection problems in mind:

1. Swamping and masking
2. Multiple clusters of varying density
3. Connected clusters

![download (1)](https://user-images.githubusercontent.com/47681284/121797110-66542900-cbdb-11eb-99a2-703370657fe8.png)

## How it works

1. **Influence space and INFLO.** For each point, take its k nearest
   neighbours and its reverse nearest neighbours (the points that count it
   among their k nearest). Their union is the point's influence space. The
   INFLO score is the mean density of the influence space divided by the
   point's own density, where density is 1 / (distance to the k-th
   neighbour). See Jin, Tung, Han and Wang, *Ranking Outliers Using Symmetric
   Neighborhood Relationship*, PAKDD 2006.
2. **Density score.** Each point's INFLO score plus the sum of its distances
   to its k nearest neighbours. Points are ranked by this score.
3. **Stratification.** Points are sorted by density score and split
   repeatedly at the mean of the remaining tail, as in head/tail breaks
   (Jiang, *Head/Tail Breaks: A New Classification Scheme for Data with a
   Heavy-Tailed Distribution*, The Professional Geographer, 2013). Splitting
   stops when a new stratum's mean INFLO reaches `mean(INFLO) + var(INFLO)`;
   that stratum and everything above it are the outlying layers.

Neighbours come from a scikit-learn `NearestNeighbors` index, and influence
spaces are built as a sparse matrix, so nothing is computed per point in
Python.

## Installation

```
git clone git@github.com:BrianCote/Ranked-Outlier-Space-Stratification.git
cd Ranked-Outlier-Space-Stratification
python -m venv .venv
source .venv/bin/activate          # fish: source .venv/bin/activate.fish
pip install .
```

## Usage

Standardize the data first: the model works on raw distances, so it is
sensitive to feature scale.

```python
import numpy as np
from sklearn.preprocessing import StandardScaler

from ross import ROSS

data = StandardScaler().fit_transform(np.loadtxt('data.csv', delimiter=','))
model = ROSS().fit(data)

model.strata_          # stratum per row, 1 = most inlying
model.density_score_   # continuous ranking score, higher = more outlying
model.inflo_           # INFLO score per row
model.n_neighbors_     # the k that was used
```

`ross.fit_predict(data)` is a shortcut that returns `strata_` directly.

### Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `n_neighbors` | `0.05` | k as a fraction of N, an int, `'sqrt'` (⌈√N⌉) or `'log'` (⌈log₂ N⌉) |
| `metric` | `'euclidean'` | Any scikit-learn `NearestNeighbors` metric |
| `n_jobs` | `None` | Parallel jobs for the neighbour search |

The model is transductive, like `LocalOutlierFactor` in its default mode: it
scores the rows it is fitted on and has no `predict` for new rows.

### Input requirements

- A numeric 2-D array with no NaN values and no more columns than rows.
- k must satisfy 1 ≤ k < N; with the default that means at least 11 rows.
- Exact duplicate rows are allowed. A zero k-distance is floored at the
  smallest positive k-distance in the data; only data in which every
  k-distance is zero is rejected.

Errors subclass `ross.exceptions.RossError` and the matching built-in
`TypeError` or `ValueError`.

## Cost

Memory is O(N·k). With the default k = 5% of N that is still quadratic in N:

| N | k = 5% of N | k = `'log'` |
| --- | --- | --- |
| 10,000 | 1.1 s, 240 MB | 0.07 s, 7 MB |
| 50,000 | 36 s, 6.0 GB | 0.5 s, 40 MB |
| 500,000 | not feasible | 11 s, 470 MB |

Timings are single-threaded, with 5 standard-normal features plus 1% uniform
outliers. Around 10 features the KD-tree that scikit-learn picks becomes
slow; at higher dimension it switches to brute force.

For large N, a fixed k or `'log'` scales close to linearly, at some cost in
accuracy (see below).

## Benchmarks

Average precision (AP) with every detector at its default settings, on 19
standardized [ADBench](https://github.com/Minqi824/ADBench) classical datasets
(OneClassSVM skips shuttle) and 80 seeded synthetic datasets covering varying
density, connected clusters, masking and swamping, with and without noise
dimensions:

| Detector | Mean AP, real | Mean AP rank, real | Mean AP, synthetic | Mean AP rank, synthetic |
| --- | --- | --- | --- | --- |
| ROSS (k = 5% of N) | 0.486 | 2.58 | 0.844 | 2.19 |
| IsolationForest | 0.482 | 2.63 | 0.744 | 4.08 |
| EllipticEnvelope | 0.459 | 3.32 | 0.798 | 2.80 |
| kNN distance (k = 5) | 0.387 | 3.53 | 0.739 | 3.24 |
| OneClassSVM | 0.349 | 4.32 | 0.656 | 4.49 |
| LocalOutlierFactor (k = 20) | 0.246 | 4.63 | 0.670 | 4.21 |

The default k = 5% of N had the best mean AP among the k strategies tried;
`'sqrt'` came within 0.01 on synthetic data but trailed by 0.03 on real data,
and small fixed k or `'log'` trailed by about 0.09.

Reproduce with `python -m bench.run e2|e3|e4|e5`; the ADBench `.npz` files go
in `bench/data/` and results are written to `bench/results/`.

## Development

```
pip install -e .
python -m unittest discover -s tests
```

`tests/make_fixtures.py` regenerates the characterization fixtures. Run it
only for a deliberate change in output, and record why in the commit message.
