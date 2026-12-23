"""
Statistics of the paper, computed from the stored error tables of one variable.

Every function reads the error tables of one experiment and writes full-precision CSV
files in <out>/summary/. The tables and figures of the paper (src/report.py) are
drawn from these files only.
"""

import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from src import storage as S
from src.config import (FOLDS, HEIGHT_BANDS, PROTOCOL, REFERENCE_N_A, RESIDUAL, SLOT_MINUTES,
                        VARIABLES)
from src.preparation import gap_set, load_data
from src.protocol import site_groups, spatial_folds
from src.statistics import (compare_sites, relocation_penalty, rmse_by, rmse_by_time_of_day,
                            summarize)

SLOTS_PER_DAY = 1440 // SLOT_MINUTES


def summary_path(out, name):
    folder = os.path.join(out, 'summary')
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, f'{name}.csv')


def newey_west_lag(out, window_minutes):
    """q = ceil(b / Delta t), in windows."""
    with open(os.path.join(out, 'protocol.json')) as f:
        return int(np.ceil(json.load(f)['purge']['b_min'] / window_minutes))


def summarize_cases(args, name, cases):
    """
    Writes <name>_metrics and <name>_tests for several cases: `cases` is a list of
    (labels, tables, q), whose labels (dict) are added as columns.
    """
    metrics, tests = [], []
    for labels, tables, q in cases:
        m, t = summarize(tables, q, args.replicates)
        metrics.append(m.assign(**labels))
        tests.append(t.assign(**labels))
    pd.concat(metrics).to_csv(summary_path(args.out, f'{name}_metrics'), index=False)
    pd.concat(tests).to_csv(summary_path(args.out, f'{name}_tests'), index=False)


# =============================================================================
# Joint interpolation (Section 5.1)
# =============================================================================

def summarize_joint(label, args):
    """Table 6 and Figures 5-7: number of sensors, gap length and time of day."""
    var, window = VARIABLES[label], PROTOCOL.window_minutes
    test = S.load_errors(args.out, 'joint', var, 'test', 'joint')

    # 30-min windows, for every number of active sensors (n_a = 4: Table 6). The
    # p-values are adjusted within each n_a, over all the pairs of methods
    by_n_a = {n_a: {m: t[t['n_a'] == n_a] for m, t in test.items()}
              for n_a in range(PROTOCOL.n_min, PROTOCOL.n_max + 1)}
    q = newey_west_lag(args.out, window)
    summarize_cases(args, f'joint_{label}',
                    [({'n_a': n_a}, tables, q) for n_a, tables in by_n_a.items()])

    # Gap length, n_a = 4 (the residual interpolators are not part of this analysis)
    reference = by_n_a[REFERENCE_N_A]
    gaps = {window: {m: t for m, t in reference.items() if m not in RESIDUAL}}
    for minutes in PROTOCOL.gap_windows:
        gaps[minutes] = S.load_errors(args.out, 'joint', var, gap_set(minutes), 'joint')
    summarize_cases(args, f'gap_{label}',
                    [({'gap_min': minutes}, tables, newey_west_lag(args.out, minutes))
                     for minutes, tables in gaps.items()])

    # RMSE by half-hour of the day. The test weeks start at 00:00, so that the slot of
    # a 30-min window is its position within the day
    slots = S.load_errors(args.out, 'joint', var, 'slots', 'joint')
    half_hours = {m: t.assign(slot=t['window'] % SLOTS_PER_DAY) for m, t in reference.items()}
    rows = [rmse_by_time_of_day(t).assign(method=m, gap_min=minutes)
            for minutes, tables in ((window, half_hours), (1440, slots)) for m, t in tables.items()]
    pd.concat(rows).to_csv(summary_path(args.out, f'time_of_day_{label}'), index=False)

    # Validation errors, epochs and times of every run (Table 10)
    runs = pd.DataFrame(S.load_runs(args.out, 'joint', var, 'joint'))
    runs.to_csv(summary_path(args.out, f'runs_{label}'), index=False)


# =============================================================================
# Strict spatial extrapolation (Section 5.2)
# =============================================================================

def in_convex_hull(points, x):
    """True if x is a convex combination of `points` (feasibility of a linear program)."""
    A = np.vstack([points.T, np.ones(len(points))])
    return linprog(np.zeros(len(points)), A_eq=A, b_eq=np.append(x, 1.0)).status == 0


def describe_sites(args):
    """Label, position, group, fold (Table 3), height band and position with respect to the
    convex hull of the training sites of the fold, for all the sites."""
    arr = load_data(args.data)[0]
    groups = site_groups(arr, PROTOCOL)
    table = pd.DataFrame({'site': range(arr.S), 'label': arr.labels, 'x': arr.coords[:, 0],
                          'y': arr.coords[:, 1], 'z': arr.coords[:, 2],
                          'group': np.select(list(groups.values()), list(groups), default='')})
    table['band'] = np.array(['low', 'mid', 'high'])[np.digitize(table['z'], HEIGHT_BANDS)]
    table['fold'], table['inside_hull'] = 0, False          # new sites: not in any fold
    main = np.where(~groups['new'])[0]
    for i, fold in enumerate(spatial_folds(arr, PROTOCOL)):
        training = arr.coords[np.setdiff1d(main, fold)]
        for s in fold:
            table.loc[s, ['fold', 'inside_hull']] = i + 1, in_convex_hull(training, arr.coords[s])
    table.to_csv(summary_path(args.out, 'sites'), index=False)
    return table


def summarize_strict(label, args):
    """Tables 7 and 8. The four folds are pooled: every site is held out exactly once."""
    var, tables = VARIABLES[label], {}
    for fold in FOLDS:
        for m, t in S.load_errors(args.out, 'strict', var, 'test', f'fold{fold}').items():
            tables.setdefault(m, []).append(t)
    tables = {m: pd.concat(parts, ignore_index=True) for m, parts in tables.items()}

    summarize_cases(args, f'strict_{label}',
                    [({}, tables, newey_west_lag(args.out, PROTOCOL.window_minutes))])
    compare_sites(tables).to_csv(summary_path(args.out, f'strict_sites_{label}'), index=False)

    # RMSE by height band and by position with respect to the convex hull
    sites = describe_sites(args)[['site', 'band', 'inside_hull']]
    rows = []
    for m, t in tables.items():
        t = t.merge(sites, on='site')
        for column in ('band', 'inside_hull'):
            rmse = rmse_by(t, [column]).rename('rmse').reset_index()
            rows.append(pd.DataFrame({'method': m, 'by': column, 'value': rmse[column].astype(str),
                                      'rmse': rmse['rmse']}))
    pd.concat(rows).to_csv(summary_path(args.out, f'strict_groups_{label}'), index=False)


# =============================================================================
# External test (Section 5.3)
# =============================================================================

def summarize_external(label, args):
    """Table 9: errors at the fixed and at the new sites, and penalty of the relocation."""
    tables = S.load_errors(args.out, 'external', VARIABLES[label], 'ext', 'joint')
    q = newey_west_lag(args.out, PROTOCOL.window_minutes)
    cases = [({'group': g}, {m: t[t['group'] == g] for m, t in tables.items()}, q)
             for g in ('fixed', 'new')]
    summarize_cases(args, f'external_{label}', cases)
    relocation_penalty(tables, args.replicates).to_csv(
        summary_path(args.out, f'external_penalty_{label}'), index=False)


def summarize_variable(label, args):
    """All the statistics of one variable."""
    summarize_joint(label, args)
    summarize_strict(label, args)
    summarize_external(label, args)
