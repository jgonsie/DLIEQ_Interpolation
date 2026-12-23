"""
Temporally blocked evaluation protocol (Section 4.2 of the paper).

Pure numpy/pandas code, independent of the models. It covers, in this order:

  1. Data        : curated files -> dense arrays indexed by (minute, site).
  2. Calendar    : week, day type and time of day in local civil time.
  3. Purge       : decorrelation lag b* of the spatial anomalies and purge b.
  4. Partition   : training, validation, test and external-test steps.
  5. Sites       : fixed, main-only and new sites; z-stratified spatial folds.
  6. Samples     : random training samples, redrawn at every epoch.
  7. Masks       : evaluation windows and their stored sets of active sensors.
  8. Batches     : (time steps, active sets) -> inputs of the models.

Conventions
-----------
* The index k (or t) refers to a regular 1-min grid in UTC. All calendar
  quantities are computed in local time.
* A *site* is a position occupied by a device. Four devices were moved between the
  main and the relocated windows, so the record has 20 sites, 16 of them occupied
  at any time: 12 fixed (both windows), 4 main-only and 4 new (relocated only).
* `O[var]` is the observation matrix: O[k, s] is True if site s has a valid
  reading of the variable at step k. Unoccupied sites have O[k, s] = False.
* An *active set* is a boolean vector over the sites: True = the reading is an
  input; the remaining observed sites are the targets.
"""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import (LOCAL_TZ, TIME_KEYS, VALID_RANGE, VARIABLES, WEATHER_COLUMNS,
                        WEATHER_KEYS)
from src.preprocessing import curated_paths


# =============================================================================
# 1. Data
# =============================================================================

@dataclass
class SiteArrays:
    """Record of the network on a regular 1-min grid with M steps and S sites."""
    grid_utc: pd.DatetimeIndex      # (M,) time grid
    site_ids: list                  # (S,) 'DEVICE@x,y,z'
    labels: list                    # (S,) label of the device in the paper, S1..S16
    coords: np.ndarray              # (S, 3) positions in metres
    Y: dict                         # variable -> (M, S) readings, NaN if missing
    O: dict                         # variable -> (M, S) bool, valid readings
    W: dict                         # weather key -> (M,) values, NaN if missing
    time_valid: np.ndarray          # (M,) bool, steps with a complete weather record

    @property
    def M(self):
        return len(self.grid_utc)

    @property
    def S(self):
        return len(self.site_ids)


def load_site_arrays(data_dir):
    """Reads the curated files of both measurement windows into a SiteArrays."""
    columns = ['ts', 'device', 'x', 'y', 'z', *VARIABLES.values(), *WEATHER_COLUMNS]
    df = pd.concat([pd.read_csv(path, usecols=columns)
                    for path in curated_paths(data_dir).values()], ignore_index=True)
    df = df.rename(columns=WEATHER_COLUMNS)
    df['ts'] = pd.to_datetime(df['ts'], utc=True)

    # Sites, ordered by device and by first appearance (main position first)
    df['site'] = (df['device'] + '@' + df['x'].astype(str) + ',' + df['y'].astype(str)
                  + ',' + df['z'].astype(str))
    sites = df.groupby('site').agg(device=('device', 'first'), start=('ts', 'min'))
    sites = sites.sort_values(['device', 'start'])
    site_ids = sites.index.tolist()
    # In the paper, the devices are labelled S1..S16 in the order of their identifiers
    order = {device: f'S{i + 1}' for i, device in enumerate(sorted(df['device'].unique()))}
    labels = [order[device] for device in sites['device']]
    coords = np.array([[float(c) for c in s.split('@')[1].split(',')] for s in site_ids])

    # Row and column of every record in the (minute, site) matrices
    grid = pd.date_range(df['ts'].min(), df['ts'].max(), freq='min')
    minute = pd.Timedelta(minutes=1)
    k = ((df['ts'] - grid[0]) // minute).to_numpy()
    s = df['site'].map({name: i for i, name in enumerate(site_ids)}).to_numpy()

    # Weather: identical for all the devices at a given minute
    first = df.drop_duplicates('ts')
    k_first = ((first['ts'] - grid[0]) // minute).to_numpy()
    W = {}
    for key in WEATHER_KEYS:
        W[key] = np.full(len(grid), np.nan)
        W[key][k_first] = first[key].to_numpy(float)
    time_valid = np.all([np.isfinite(w) for w in W.values()], axis=0)

    # Readings: values out of the valid range are discarded
    Y, O = {}, {}
    for var in VARIABLES.values():
        Y[var] = np.full((len(grid), len(site_ids)), np.nan)
        Y[var][k, s] = df[var].to_numpy(float)
        low, high = VALID_RANGE[var]
        Y[var][~((Y[var] >= low) & (Y[var] < high))] = np.nan
        O[var] = np.isfinite(Y[var]) & time_valid[:, None]
    return SiteArrays(grid, site_ids, labels, coords, Y, O, W, time_valid)


# =============================================================================
# 2. Calendar
# =============================================================================

def calendar_features(arr, cfg):
    """Calendar quantities (local time) of every step of the grid, as (M,) arrays."""
    local = arr.grid_utc.tz_convert(LOCAL_TZ)
    date = np.array(local.date)
    first_day = pd.Timestamp(cfg.first_monday).date()
    days = np.array([(d - first_day).days for d in date])
    dayofweek = local.day_of_week.to_numpy()
    return {'date': date,
            'week': days // 7 + 1,                                      # 1, 2, ...
            'tod': local.hour.to_numpy() + local.minute.to_numpy() / 60,    # hours
            'dayofweek': dayofweek,                                     # 0 = Monday
            'nonworking': (dayofweek >= 5).astype(float)}               # weekends


def week_roles(cal, cfg):
    """Role ('train', 'val', 'test', 'ext' or '') of every step, from its week."""
    roles = np.full(len(cal['week']), '', dtype=object)
    for week, role in cfg.week_roles.items():
        roles[cal['week'] == week] = role
    return roles


# =============================================================================
# 3. Purge length (Section 4.2.2)
# =============================================================================

def contiguous_runs(mask):
    """List of (start, end) of the runs of True of a boolean vector; `end` exclusive."""
    step = np.diff(np.concatenate([[False], mask, [False]]).astype(int))
    return list(zip(np.where(step == 1)[0], np.where(step == -1)[0]))


def spatial_anomalies(Y, O):
    """a[k, s] = Y[k, s] - mean of the readings of all the sites at step k."""
    n = O.sum(axis=1)
    total = np.where(O, Y, 0.0).sum(axis=1)
    room = np.divide(total, n, out=np.full(len(n), np.nan), where=n > 0)
    return np.where(O, Y - room[:, None], np.nan)


def blockwise_acf(a, valid, blocks, max_lag):
    """
    Sample autocorrelation of one series, rho(lag) for lag = 0..max_lag. Only pairs of
    valid steps of the same block count, so that no pair spans an evaluation week,
    and every lag is normalized by its own number of pairs. The sums over pairs are
    convolutions, computed with the FFT.
    """
    mean = a[valid].mean()
    products, pairs = np.zeros(max_lag + 1), np.zeros(max_lag + 1)
    for start, end in blocks:
        ok = valid[start:end]
        x = np.where(ok, a[start:end] - mean, 0.0)      # missing steps contribute 0
        n = end - start
        n_fft = 1 << int(np.ceil(np.log2(2 * n)))       # zero padding: no wrap-around
        lags = min(max_lag + 1, n)
        spectrum = np.fft.rfft(x, n_fft)
        products[:lags] += np.fft.irfft(spectrum * np.conj(spectrum), n_fft)[:lags]
        spectrum = np.fft.rfft(ok.astype(float), n_fft)
        pairs[:lags] += np.round(np.fft.irfft(spectrum * np.conj(spectrum), n_fft)[:lags])
    with np.errstate(invalid='ignore', divide='ignore'):
        covariance = products / pairs
    return covariance / covariance[0]


def purge_length(arr, cal, cfg):
    """
    Decorrelation lag of every variable, b* (their maximum) and purge length b, in
    minutes. The lag of a variable is the first one at which the autocorrelation of
    the spatial anomaly, averaged over the sites, falls below rho0. It uses the
    training weeks only (before the purge). b = max(b*, 6 h), rounded up to 1 h.
    """
    is_train = week_roles(cal, cfg) == 'train'
    blocks = contiguous_runs(is_train)
    max_lag = int(cfg.max_lag_hours * 60)
    lags = {}
    for var in VARIABLES.values():
        anomalies = spatial_anomalies(arr.Y[var], arr.O[var])
        acfs = []
        for s in range(arr.S):
            valid = arr.O[var][:, s] & is_train
            if valid.any():                      # sites occupied in the main window
                acfs.append(blockwise_acf(anomalies[:, s], valid, blocks, max_lag))
        below = np.where(np.nanmean(acfs, axis=0) < cfg.rho0)[0]
        lags[var] = int(below[0]) if len(below) else max_lag
    b_star = max(lags.values())
    b = 60 * math.ceil(max(b_star, 60 * cfg.min_purge_hours) / 60)
    return {'lag_min': lags, 'b_star_min': b_star, 'b_min': b}


# =============================================================================
# 4. Partition (Section 4.2.1)
# =============================================================================

@dataclass
class Partition:
    """Steps of every subset after the purge, as (M,) boolean vectors."""
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    ext: np.ndarray

    def days(self):
        """Duration of every subset, in days."""
        return {k: round(float(v.sum()) / 1440, 2) for k, v in vars(self).items()}


def distance_to(mask):
    """Distance, in steps, from every index to the closest True of `mask`."""
    index = np.arange(len(mask))
    where = np.where(mask)[0]
    position = np.searchsorted(where, index)               # first True at or after index
    after = where[np.minimum(position, len(where) - 1)]
    before = where[np.maximum(position - 1, 0)]
    return np.minimum(np.abs(index - before), np.abs(index - after))


def make_partition(arr, cal, cfg, b):
    """
    Roles of the weeks and purge: removes the training steps closer than b minutes to
    any evaluation block and the validation steps closer than b to a test block.
    """
    roles = week_roles(cal, cfg)
    test, ext, val = roles == 'test', roles == 'ext', roles == 'val'
    train = (roles == 'train') & (distance_to(val | test | ext) >= b)
    val = val & (distance_to(test) >= b)
    return Partition(*(mask & arr.time_valid for mask in (train, val, test, ext)))


# =============================================================================
# 5. Sites and spatial folds (Section 4.2.6)
# =============================================================================

def site_groups(arr, cfg):
    """Group of every site, by the windows it is occupied in: (S,) bool vectors."""
    is_main = np.asarray(arr.grid_utc < pd.Timestamp(cfg.relocation_utc, tz='UTC'))
    occupied = np.any(list(arr.O.values()), axis=0)
    main, relocated = occupied[is_main].any(axis=0), occupied[~is_main].any(axis=0)
    return {'fixed': main & relocated, 'main_only': main & ~relocated, 'new': relocated & ~main}


def spatial_folds(arr, cfg):
    """
    z-stratified folds of the 16 sites of the main window: the sites are sorted by
    height and split into four consecutive groups; each group is shuffled and dealt
    one site per fold. Returns a list with the site indices of every fold.
    """
    rng = np.random.default_rng(cfg.fold_seed)
    groups = site_groups(arr, cfg)
    main = np.where(groups['fixed'] | groups['main_only'])[0]
    n_folds = len(main) // cfg.fold_size
    by_height = sorted([(i, arr.coords[i, 2]) for i in main], key=lambda site: site[1])
    folds = [[] for _ in range(n_folds)]
    for g in range(cfg.fold_size):
        group = by_height[g * n_folds:(g + 1) * n_folds]
        rng.shuffle(group)
        for fold, (site, _) in zip(folds, group):
            fold.append(site)
    return [np.array(sorted(fold)) for fold in folds]


def hide_sites(arr, sites):
    """Copy of `arr` in which the given sites are never observed (strict regime)."""
    O = {var: o.copy() for var, o in arr.O.items()}
    for o in O.values():
        o[:, sites] = False
    return SiteArrays(arr.grid_utc, arr.site_ids, arr.labels, arr.coords, arr.Y, O, arr.W,
                      arr.time_valid)


# =============================================================================
# 6. Training samples (Section 4.2.3)
# =============================================================================

def epoch_samples(train_steps, O, n_range, cfg, rng, batch_size):
    """
    Random training samples of one epoch, as a list of batches (t, active):
      * |T_train| / nu time steps are drawn without replacement;
      * every batch has one number of active sensors n_a, which cycles over
        n_range = (n_min, ..., n_max) from a random starting value;
      * every step has its own active set, uniform among the observed sites.
    """
    steps = np.where(train_steps)[0]
    n = math.ceil(len(steps) / cfg.subsample_factor)
    steps = rng.choice(steps, size=n, replace=False)
    offset = int(rng.integers(len(n_range)))
    batches = []
    for b, i in enumerate(range(0, n, batch_size)):
        t = steps[i:i + batch_size]
        n_a = n_range[(b + offset) % len(n_range)]
        active = np.zeros((len(t), O.shape[1]), dtype=bool)
        for row, step in zip(active, t):
            row[rng.choice(np.where(O[step])[0], size=n_a, replace=False)] = True
        batches.append((t, active))
    return batches


# =============================================================================
# 7. Evaluation windows and stored masks (Section 4.2.4)
# =============================================================================

@dataclass
class Windows:
    """Consecutive disjoint windows that cover a set of evaluation steps."""
    start: np.ndarray         # (n_w,) first step of the window
    steps: list               # (n_w,) evaluated steps of every window
    block: np.ndarray         # (n_w,) contiguous block (week) of the window
    date: np.ndarray          # (n_w,) local date
    nonworking: np.ndarray    # (n_w,) day type


def make_windows(steps, cal, cfg, minutes):
    """
    Divides every contiguous block of `steps` into windows of `minutes`. The test
    blocks start on Monday at 00:00, so that the 24-h windows are calendar days.
    One of every `eval_stride` minutes of the window is evaluated.
    """
    rows = []
    for block, (first, last) in enumerate(contiguous_runs(steps)):
        for start in range(first, last, minutes):
            evaluated = np.arange(start, min(start + minutes, last), cfg.eval_stride)
            rows.append((start, evaluated, block, str(cal['date'][start]),
                         bool(cal['nonworking'][start])))
    start, evaluated, block, date, nonworking = zip(*rows)
    return Windows(np.array(start), list(evaluated), np.array(block), np.array(date),
                   np.array(nonworking))


def make_test_masks(windows, O, n_a_values, cfg, seed, candidates=None):
    """
    Stored masks of a test set: for every n_a, a boolean array (n_w, R, S) with the R
    active sets of every window, which are constant along the window. The active sensors
    are drawn among `candidates` ((S,) bool; default: all the sites).
    """
    rng = np.random.default_rng(seed)
    S = O.shape[1]
    candidates = np.ones(S, bool) if candidates is None else candidates
    masks = {}
    for n_a in n_a_values:
        masks[n_a] = np.zeros((len(windows.start), cfg.n_masks, S), dtype=bool)
        for w, steps in enumerate(windows.steps):
            available = np.where(O[steps].all(axis=0) & candidates)[0]
            for r in range(cfg.n_masks):
                masks[n_a][w, r, rng.choice(available, size=n_a, replace=False)] = True
    return masks


def make_validation_masks(windows, O, n_range, seed):
    """
    Stored masks of the validation set: one active set per window, with n_a cycling
    over n_range. Same format as make_test_masks: {n_a: (n_w, 1, S)}, in which the
    windows evaluated with other values of n_a are empty (all False).
    """
    rng = np.random.default_rng(seed)
    masks = {n_a: np.zeros((len(windows.start), 1, O.shape[1]), dtype=bool) for n_a in n_range}
    for w, steps in enumerate(windows.steps):
        n_a = n_range[w % len(n_range)]
        available = np.where(O[steps].all(axis=0))[0]
        masks[n_a][w, 0, rng.choice(available, size=n_a, replace=False)] = True
    return masks


def expand_masks(windows, masks):
    """Indices (window, mask, step) of all the entries of the non-empty masks."""
    w, r = np.nonzero(masks.any(axis=2))
    lengths = [len(windows.steps[i]) for i in w]
    steps = np.concatenate([windows.steps[i] for i in w])
    return np.repeat(w, lengths), np.repeat(r, lengths), steps


# =============================================================================
# 8. Batches
# =============================================================================

def build_batch(arr, cal, var, t, active, n_sites):
    """
    Inputs and targets of B samples (time steps `t`, active sets `active` (B, S)). All
    the samples must have the same number of active sensors n_a.

    Returns (x, y, sites):
      x['readings']  (B, n_a)      readings of the active sensors
      x['positions'] (B, n_a, 3)   their coordinates (m)
      x['targets']   (B, K, 3)     coordinates of the target sites (m)
      x['weather']   (B, 7)        WEATHER_KEYS
      x['time']      (B, 3)        TIME_KEYS
      y              (B, K)        readings of the target sites
      sites          (B, K)        index of the target sites

    K = n_sites - n_a. If a sample has fewer targets (held-out sites in the strict
    regime), the remaining slots are padding: y = NaN and sites = -1, which are
    ignored by the loss and by the evaluation; their coordinates repeat the first target.
    """
    Y, O = arr.Y[var], arr.O[var]
    B, n_a = len(t), int(active[0].sum())
    K = n_sites - n_a
    active_sites = np.nonzero(active)[1].reshape(B, n_a)      # sorted by site

    is_target = O[t] & ~active
    n_targets = is_target.sum(axis=1)
    order = np.argsort(~is_target, axis=1, kind='stable')[:, :K]     # targets first
    padding = np.arange(K)[None, :] >= n_targets[:, None]
    slots = np.where(padding, order[:, :1], order)

    x = {'readings': Y[t[:, None], active_sites],
         'positions': arr.coords[active_sites],
         'targets': arr.coords[slots],
         'weather': np.stack([arr.W[key][t] for key in WEATHER_KEYS], axis=1),
         'time': np.stack([cal[key][t] for key in TIME_KEYS], axis=1).astype(float)}
    y = np.where(padding, np.nan, Y[t[:, None], slots])
    return x, y, np.where(padding, -1, order)


def normalization_sample(arr, cal, var, train_steps, n_a, n_sites, size=20_000, seed=0):
    """Random training batch from which the normalization constants are computed."""
    rng = np.random.default_rng(seed)
    steps = np.where(train_steps)[0]
    t = rng.choice(steps, size=min(size, len(steps)), replace=False)
    active = np.zeros((len(t), arr.S), dtype=bool)
    for row, step in zip(active, t):
        row[rng.choice(np.where(arr.O[var][step])[0], size=n_a, replace=False)] = True
    return build_batch(arr, cal, var, t, active, n_sites)[0]
