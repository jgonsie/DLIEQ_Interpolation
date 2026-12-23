"""
Evaluation of a method on the stored masks, common to the networks and the baselines.

A method is a function ``predict(x, context) -> (B, K) array``, where x is the input
of protocol.build_batch and `context` gives the baselines the information they need:

    t        (B,)     time step of every sample
    active   (B, S)   active sets
    sites    (B, K)   target sites (-1 = padding)
    start    (B,)     first step of the evaluation window
    last     (B,)     last evaluated step of the window

The errors are stored as an *error table* with one row per (n_a, window, site) and the
sufficient statistics of the entries (minutes and masks) of the row:

    n    number of entries
    sse  sum of squared errors
    sae  sum of absolute errors
    sum  sum of the true readings

All the metrics, intervals and tests of the paper are computed from these tables.
"""

import time

import numpy as np
import pandas as pd

from src import protocol as P
from src.config import REFERENCE_N_A

SUMS = ['n', 'sse', 'sae', 'sum']
CHUNK = 8192                      # samples evaluated at once


def error_table(prep, set_name, predict, slot_minutes=None):
    """
    Error table of a method on one evaluation set ('val', 'test', 'ext' or
    'test_<minutes>min'). With `slot_minutes`, the errors of every window are split into
    slots of that length from the start of the window (additional column 'slot').
    """
    arr = prep.arr_train if set_name == 'val' else prep.arr
    windows, S = prep.windows[set_name], prep.arr.S
    last = np.array([steps[-1] for steps in windows.steps])
    n_windows = len(windows.start)
    n_slots = 1
    if slot_minutes is not None:
        n_slots = int(np.ceil((last - windows.start + 1).max() / slot_minutes))

    parts = []
    for n_a, masks in prep.masks[set_name].items():
        w_all, r_all, t_all = P.expand_masks(windows, masks)
        sums = np.zeros((len(SUMS), n_windows * n_slots * S))       # one column per row
        for i in range(0, len(t_all), CHUNK):
            w, r, t = w_all[i:i + CHUNK], r_all[i:i + CHUNK], t_all[i:i + CHUNK]
            active = masks[w, r]
            x, y, sites = P.build_batch(arr, prep.cal, prep.var, t, active, prep.n_sites)
            context = {'t': t, 'active': active, 'sites': sites,
                       'start': windows.start[w], 'last': last[w]}
            ok = sites >= 0                                          # not padding
            error = (np.asarray(predict(x, context)) - y)[ok]
            slot = 0 if slot_minutes is None else (t - windows.start[w]) // slot_minutes
            row = (((w * n_slots + slot) * S)[:, None] + sites)[ok]
            for total, value in zip(sums, (np.ones_like(error), error ** 2, np.abs(error), y[ok])):
                np.add.at(total, row, value)
        row = np.where(sums[0] > 0)[0]
        part = pd.DataFrame({'n_a': n_a, 'window': row // S // n_slots, 'site': row % S,
                             **dict(zip(SUMS, sums[:, row]))})
        if slot_minutes is not None:
            part['slot'] = (row // S) % n_slots
        parts.append(part)

    # Description of the window and of the site of every row
    table = pd.concat(parts, ignore_index=True)
    table['date'] = windows.date[table['window']]
    table['nonworking'] = windows.nonworking[table['window']]
    table['block'] = windows.block[table['window']]
    group = np.select(list(prep.groups.values()), list(prep.groups), default='')
    table['group'] = group[table['site']]
    return table


def merge_slots(table):
    """Error table without the column 'slot', adding up the slots of every window."""
    keys = [c for c in table.columns if c not in (*SUMS, 'slot')]
    return table.groupby(keys, as_index=False)[SUMS].sum()


def metrics(n, sse, sae, total):
    """RMSE, MAE (physical units) and CV-RMSE (%) from the sufficient statistics."""
    rmse = np.sqrt(sse / n)
    return {'rmse': rmse, 'mae': sae / n, 'cvrmse': 100 * rmse / (total / n)}


def validation_error(prep, predict):
    """CV-RMSE (%) on the validation set."""
    table = error_table(prep, 'val', predict)
    return metrics(*(table[c].sum() for c in SUMS))['cvrmse']


def inference_time(prep, predict, repeats=200):
    """
    Mean time (s) to predict all the targets of one time step from n_a = 4 active sensors.
    The first call is discarded (graph tracing of the networks, cached weights).
    """
    windows = prep.windows['test']
    t = windows.steps[0][:1]
    active = prep.masks['test'][REFERENCE_N_A][0, :1]
    x, _, sites = P.build_batch(prep.arr, prep.cal, prep.var, t, active, prep.n_sites)
    context = {'t': t, 'active': active, 'sites': sites, 'start': windows.start[:1],
               'last': windows.steps[0][-1:]}
    predict(x, context)
    start = time.perf_counter()
    for _ in range(repeats):
        predict(x, context)
    return (time.perf_counter() - start) / repeats
