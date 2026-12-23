"""
Common preparation of the experiments: data, purge, partition, windows and masks.

Everything that defines the evaluation is computed here once and shared by all the
methods, so that every comparison is paired. Two regimes are considered:

  * joint regime  (fold=None): the 16 sites are observed in training. Used by the
    joint interpolation and by the external test;
  * strict regime (fold=1..4): the sites of the fold are never observed in training
    or validation, and they are the only targets that are evaluated.
"""

import functools
import json
import os
from dataclasses import dataclass

import numpy as np

from src import protocol as P
from src.config import PROTOCOL, REFERENCE_N_A


@dataclass
class Prepared:
    """Data and evaluation protocol of one variable and regime."""
    var: str                    # column name of the variable
    regime: str                 # 'joint' or 'fold<i>'
    cfg: object                 # ProtocolConfig
    arr: P.SiteArrays           # all the sites: used in the test sets
    arr_train: P.SiteArrays     # without the held-out sites: training and validation
    cal: dict                   # calendar features
    purge: dict                 # decorrelation lags and purge length
    partition: P.Partition
    groups: dict                # site groups: fixed, main_only, new
    held_out: np.ndarray        # indices of the held-out sites (empty if joint)
    n_range: tuple              # numbers of active sensors in training
    n_sites: int                # sites occupied at any time (16)
    windows: dict               # set name -> Windows
    masks: dict                 # set name -> {n_a: (n_w, R, S)}


@functools.lru_cache(maxsize=1)
def load_data(data_dir):
    """Data, calendar and purge, common to all the variables (read once per process)."""
    arr = P.load_site_arrays(data_dir)
    cal = P.calendar_features(arr, PROTOCOL)
    return arr, cal, P.purge_length(arr, cal, PROTOCOL)


def gap_set(minutes):
    """Name of the test set with windows of the given length: 'test_120min', ..."""
    return f'test_{minutes}min'


def prepare(var, data_dir, out_dir, fold=None):
    """Prepares one variable in the joint (fold=None) or strict (fold=1..4) regime."""
    cfg = PROTOCOL
    arr, cal, purge = load_data(data_dir)
    partition = P.make_partition(arr, cal, cfg, purge['b_min'])
    groups = P.site_groups(arr, cfg)

    if fold is None:
        regime, held_out, arr_train = 'joint', np.array([], dtype=int), arr
        n_range = tuple(range(cfg.n_min, cfg.n_max + 1))
    else:
        regime, held_out = f'fold{fold}', P.spatial_folds(arr, cfg)[fold - 1]
        arr_train = P.hide_sites(arr, held_out)
        n_range = (REFERENCE_N_A,)

    # Evaluation windows of every set
    windows = {'val': P.make_windows(partition.val, cal, cfg, cfg.window_minutes),
               'test': P.make_windows(partition.test, cal, cfg, cfg.window_minutes)}
    if fold is None:
        windows['ext'] = P.make_windows(partition.ext, cal, cfg, cfg.window_minutes)
        for minutes in cfg.gap_windows:
            windows[gap_set(minutes)] = P.make_windows(partition.test, cal, cfg, minutes)

    # Masks: read from disk if they exist, otherwise generated and stored
    path = os.path.join(out_dir, 'masks', f'{var}__{regime}.npz')
    if os.path.exists(path):
        masks = load_masks(path)
    else:
        masks = generate_masks(cfg, windows, arr.O[var], arr_train.O[var], n_range, held_out,
                               groups['fixed'])
        save_masks(path, masks)

    write_protocol(out_dir, arr, cfg, purge, partition)
    n_sites = int(arr.O[var].sum(axis=1).max())
    return Prepared(var, regime, cfg, arr, arr_train, cal, purge, partition, groups, held_out,
                    n_range, n_sites, windows, masks)


def generate_masks(cfg, windows, O, O_train, n_range, held_out, fixed):
    """Masks of every set. Each set has its own random stream, derived from mask_seed."""
    seed = cfg.mask_seed
    masks = {'val': P.make_validation_masks(windows['val'], O_train, n_range, seed)}
    # Test weeks. Held-out sites are never active, so that they are always targets
    candidates = ~np.isin(np.arange(O.shape[1]), held_out)
    masks['test'] = P.make_test_masks(windows['test'], O, n_range, cfg, seed + 1, candidates)
    if 'ext' in windows:
        # Relocated layout: only the fixed sites are active, so that the four new
        # sites are always targets
        masks['ext'] = P.make_test_masks(windows['ext'], O, (REFERENCE_N_A,), cfg, seed + 2, fixed)
        # Longer windows of the gap-length analysis. The seeds follow the
        # alphabetical order of the lengths ('120' < '1440' < '360')
        for i, minutes in enumerate(sorted(cfg.gap_windows, key=str)):
            name = gap_set(minutes)
            masks[name] = P.make_test_masks(windows[name], O, (REFERENCE_N_A,), cfg, seed + 10 + i)
    return masks


def save_masks(path, masks):
    """
    One compressed file per variable and regime. It is written with a temporary name and
    then renamed, so that a parallel process never reads an incomplete file.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = f'{path}.{os.getpid()}.tmp.npz'
    np.savez_compressed(temporary, **{f'{name}__{n_a}': m for name, by_n_a in masks.items()
                                      for n_a, m in by_n_a.items()})
    os.replace(temporary, path)


def load_masks(path):
    """Inverse of save_masks."""
    masks = {}
    with np.load(path) as data:
        for key in data.files:
            name, n_a = key.split('__')
            masks.setdefault(name, {})[int(n_a)] = data[key]
    return masks


def write_protocol(out_dir, arr, cfg, purge, partition):
    """Writes the values derived from the data: lags, purge, duration of the sets, folds."""
    folds = P.spatial_folds(arr, cfg)
    info = {'purge': purge, 'days': partition.days(),
            'folds': {i + 1: [arr.labels[s] for s in fold] for i, fold in enumerate(folds)}}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'protocol.json'), 'w') as f:
        json.dump(info, f, indent=1)
