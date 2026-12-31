# Ranked Outlier Space Stratification (R.O.S.S.)

R.O.S.S. takes a float-valued N×M array and labels every row with a stratum of outlierness: 1 is the most
inlying layer, and the highest label is the most outlying. The number of strata, and with it the share of
outliers, is estimated from the data itself rather than set by a contamination rate. The method is fully
deterministic: there is no random seed.

It was designed with three classic outlier-detection problems in mind:

1. Swamping and masking
2. Multiple clusters of varying density
3. Connected clusters

![download (1)](https://user-images.githubusercontent.com/47681284/121797110-66542900-cbdb-11eb-99a2-703370657fe8.png)

## How it works

1. **Influence space and INFLO.** For each point, take its k nearest neighbours and its reverse nearest
   neighbours (the points that count it among their k nearest). Their union is the point's influence space.
   The INFLO score is the mean density of the influence space divided by the point's own density, where
   density is 1 / (distance to the k-th neighbour). See Jin, Tung, Han and Wang, *Ranking Outliers Using
   Symmetric Neighborhood Relationship*, PAKDD 2006.
2. **Density score.** Each point's INFLO score plus the sum of its distances to its k nearest neighbours.
3. **Stratification.** Points are sorted by density score and split repeatedly at the mean of the remaining
   tail, as in head/tail breaks (Jiang, *Head/Tail Breaks: A New Classification Scheme for Data with a
   Heavy-Tailed Distribution*, The Professional Geographer, 2013). Splitting stops when a new stratum's mean
   INFLO reaches `mean(INFLO) + var(INFLO)`; that stratum and everything above it are the outlying layers.

The neighbourhood size k is 5% of N, a default chosen by experiment.

## Cost

The model builds the full pairwise distance matrix, so time and memory grow as O(N²): about 8·N² bytes,
or 3.2 GB at N = 20,000. Work to remove this limit is planned.

## Installation

```
git clone git@github.com:BrianCote/Ranked-Outlier-Space-Stratification.git
cd Ranked-Outlier-Space-Stratification
python -m venv .venv
source .venv/bin/activate          # fish: source .venv/bin/activate.fish
pip install .
```

## Usage

Standardize the data first: the model works on raw distances, so it is sensitive to feature scale.

```python
import numpy as np
from ross import model

data = np.loadtxt('/path/to/data.csv', delimiter=',')
standardized = (data - data.mean(axis=0)) / data.std(axis=0)
strata = model.fit_predict(standardized)
outliers = strata == strata.max()
```

Input requirements:

- A 2-D numpy array with no NaN values and no more columns than rows.
- At least 11 rows, so that k = round(0.05 · N) is at least 1.
- No point repeated more than k times: duplicates would make a k-distance zero.

## Development

```
pip install -e .
python -m unittest discover -s tests
```

`tests/make_fixtures.py` regenerates the characterization fixtures. Run it only for a deliberate change in
output, and record why in the commit message.
