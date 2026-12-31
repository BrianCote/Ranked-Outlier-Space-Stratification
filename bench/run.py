"""Run benchmark experiments E2-E6 and write CSV results to bench/results.
Usage: python -m bench.run e2|e3|e4|e5|e6"""
import csv
import sys
import time
import tracemalloc
from itertools import chain
from pathlib import Path

import numpy as np

from bench import datasets, detectors, metrics
from ross import ROSS
from ross.estimator import resolve_n_neighbors

RESULTS_DIR = Path(__file__).parent / 'results'
K_STRATEGIES = (10, 20, 50, 0.01, 0.025, 0.05, 0.1, 'sqrt', 'log')
SCALING_STRATEGIES = (0.05, 20, 'sqrt', 'log')
MAX_KNN_ENTRIES = 200_000_000
SCALING_SIZES = (1_000, 5_000, 10_000, 50_000, 100_000, 500_000)
SCALING_DIMS = (2, 5, 10, 50, 100)
LOW_DIM_LIMIT = 10
HIGH_DIM_MAX_SAMPLES = 100_000


def all_datasets():
    return chain(datasets.real_datasets(), datasets.synthetic_datasets())


def run_e2():
    rows = []
    for n_samples in SCALING_SIZES:
        for n_features in SCALING_DIMS:
            if n_features > LOW_DIM_LIMIT and n_samples > HIGH_DIM_MAX_SAMPLES:
                continue
            data = datasets.gaussian_with_outliers(n_samples, n_features, 0)
            for strategy in SCALING_STRATEGIES:
                k = resolve_n_neighbors(strategy, n_samples)
                row = {'n': n_samples, 'm': n_features,
                       'strategy': strategy, 'k': k}
                if n_samples * k > MAX_KNN_ENTRIES:
                    rows.append(row | {'status': 'skipped: N*k too large'})
                    continue
                row |= _timed(lambda: ROSS(n_neighbors=k).fit(data))[1]
                rows.append(row | {'status': 'ok'})
                _progress(row)
    _write('e2', rows)


def run_e3():
    rows = []
    for name, data, labels in all_datasets():
        for strategy in K_STRATEGIES:
            row = {'dataset': name, 'strategy': strategy}
            rows.append(row | _evaluate_ross(data, labels, strategy))
            _progress(rows[-1])
    _write('e3', rows)


def run_e4(strategy=0.05):
    rows = []
    for name, data, labels in all_datasets():
        try:
            fitted = _guarded_fit(data, strategy)
        except Exception as error:
            rows.append({'dataset': name, 'status': _error_text(error)})
            continue
        for arm, scores in detectors.ablation_scores(fitted).items():
            rows.append({'dataset': name, 'arm': arm, 'status': 'ok'}
                        | metrics.score_metrics(labels, scores))
        _progress(rows[-1])
    _write('e4', rows)


def run_e5(strategy=0.05):
    rows = []
    candidates = {'ross': lambda data, seed: detectors.ross_scores(
        data, strategy, seed)} | detectors.BASELINES
    for name, data, labels in all_datasets():
        for detector, score in candidates.items():
            row = {'dataset': name, 'detector': detector}
            try:
                (scores, _), cost = _timed(lambda: score(data, seed=0))
            except Exception as error:
                rows.append(row | {'status': _error_text(error)})
                continue
            rows.append(row | {'status': 'ok'} | cost
                        | metrics.score_metrics(labels, scores))
            _progress(rows[-1])
    _write('e5', rows)


def run_e6(k_min=10, k_max=50, step=10):
    rows = []
    for name, data, labels in all_datasets():
        try:
            fits, cost = _timed(lambda: [
                ROSS(n_neighbors=k).fit(data)
                for k in range(k_min, k_max + 1, step)])
        except Exception as error:
            rows.append({'dataset': name, 'status': _error_text(error)})
            continue
        stacked = np.array([fitted.density_score_ for fitted in fits])
        ranks = np.argsort(np.argsort(stacked, axis=1), axis=1)
        for arm, scores in (('mean_rank', ranks.mean(axis=0)),
                            ('max_rank', ranks.max(axis=0))):
            rows.append({'dataset': name, 'arm': arm, 'status': 'ok'}
                        | cost | metrics.score_metrics(labels, scores))
        _progress(rows[-1])
    _write('e6', rows)


def _evaluate_ross(data, labels, strategy):
    try:
        fitted, cost = _timed(lambda: _guarded_fit(data, strategy))
    except Exception as error:
        return {'status': _error_text(error)}
    return ({'status': 'ok', 'k': fitted.n_neighbors_} | cost
            | metrics.score_metrics(labels, fitted.density_score_)
            | metrics.strata_metrics(labels, fitted.strata_))


def _guarded_fit(data, strategy):
    k = resolve_n_neighbors(strategy, len(data))
    if len(data) * k > MAX_KNN_ENTRIES:
        raise RuntimeError('skipped: N*k too large')
    return ROSS(n_neighbors=k).fit(data)


def _timed(work):
    tracemalloc.start()
    start = time.perf_counter()
    result = work()
    seconds = time.perf_counter() - start
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return result, {'seconds': seconds, 'peak_mb': peak / 2**20}


def _error_text(error):
    return f'{type(error).__name__}: {error}'[:120]


def _progress(row):
    print({key: (round(value, 3) if isinstance(value, float) else value)
           for key, value in row.items()}, flush=True)


def _write(experiment, rows):
    RESULTS_DIR.mkdir(exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with open(RESULTS_DIR / f'{experiment}.csv', 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


EXPERIMENTS = {'e2': run_e2, 'e3': run_e3, 'e4': run_e4, 'e5': run_e5,
               'e6': run_e6}

if __name__ == '__main__':
    EXPERIMENTS[sys.argv[1]]()
