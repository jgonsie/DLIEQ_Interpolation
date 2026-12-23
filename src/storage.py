"""
Files of the results, and random seeds of the networks.

    <out>/seeds.json                     random seeds of the networks
    <out>/masks/                         evaluation masks
    <out>/protocol.json                  purge, duration of the sets and folds
    <out>/<experiment>/weights/<var>/    best weights of every network
    <out>/<experiment>/history/<var>/    loss of every epoch
    <out>/<experiment>/runs/<var>/       validation error, times, hyperparameters (JSON)
    <out>/<experiment>/errors/<var>/     error tables (src/evaluation.py)
    <out>/summary/                       metrics, intervals and tests, full precision
    <out>/paper/                         tables and figures of the paper

A *run* is one method with one seed in one regime. Deterministic methods (baselines) have
seed -1. Existing files are never recomputed, so that an interrupted execution can be
resumed with the same command.
"""

import glob
import json
import os

import numpy as np
import pandas as pd

DETERMINISTIC = -1               # seed of the baselines


def _path(out, experiment, kind, var, name):
    folder = os.path.join(out, experiment, kind, var)
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, name)


def errors_path(out, experiment, var, method, set_name, seed, regime):
    return _path(out, experiment, 'errors', var,
                 f'{method}__{set_name}__seed{seed}__{regime}.csv.gz')


def weights_path(out, experiment, var, method, seed, regime):
    return _path(out, experiment, 'weights', var, f'{method}__seed{seed}__{regime}.weights.h5')


def history_path(out, experiment, var, method, seed, regime):
    return _path(out, experiment, 'history', var, f'{method}__seed{seed}__{regime}.csv')


def run_path(out, experiment, var, method, seed, regime):
    return _path(out, experiment, 'runs', var, f'{method}__seed{seed}__{regime}.json')


# =============================================================================
# Error tables
# =============================================================================

def save_errors(table, path, method, seed, regime):
    """Written under a temporary name and renamed: a file on disk is always complete."""
    table.assign(method=method, seed=seed, regime=regime).to_csv(
        path + '.tmp', index=False, compression='gzip')
    os.replace(path + '.tmp', path)


def load_errors(out, experiment, var, set_name, regime):
    """
    Error tables of every method on one set: dict method -> table with all its seeds.
    The methods are sorted by name.
    """
    tables = {}
    pattern = errors_path(out, experiment, var, '*', set_name, '*', regime)
    for path in sorted(glob.glob(pattern)):
        table = pd.read_csv(path)
        tables.setdefault(table['method'].iloc[0], []).append(table)
    return {method: pd.concat(parts, ignore_index=True) for method, parts in tables.items()}


# =============================================================================
# Information of the runs
# =============================================================================

def save_run(out, experiment, var, method, seed, regime, info):
    with open(run_path(out, experiment, var, method, seed, regime), 'w') as f:
        json.dump({'method': method, 'seed': seed, 'regime': regime, **info}, f, indent=1,
                  default=float)


def load_runs(out, experiment, var, regime, method='*'):
    """Information of all the runs of a method (default: of every method), sorted."""
    runs = []
    for path in sorted(glob.glob(run_path(out, experiment, var, method, '*', regime))):
        with open(path) as f:
            runs.append(json.load(f))
    return runs


# =============================================================================
# Random seeds of the networks
# =============================================================================

def random_seeds(out, n):
    """
    Seeds of the n initializations of every network. They are drawn at random (entropy of
    the operating system) by the first process that uses the folder `out`, and stored in
    <out>/seeds.json. Later calls read that file, so that an interrupted execution is
    resumed with its own seeds and parallel processes share them.
    """
    path = os.path.join(out, 'seeds.json')
    if not os.path.exists(path):
        os.makedirs(out, exist_ok=True)
        seeds = np.random.default_rng().choice(2 ** 31, size=n, replace=False)
        temporary = f'{path}.{os.getpid()}.tmp'
        with open(temporary, 'w') as f:
            json.dump(sorted(seeds.tolist()), f)
        try:
            os.link(temporary, path)         # fails if another process was faster
        except FileExistsError:
            pass
        os.remove(temporary)
    with open(path) as f:
        return tuple(json.load(f))
