"""
Statistical inference on the error tables (Section 4.4).

  * Point estimates: RMSE, MAE and CV-RMSE of the seed-averaged errors.
  * Confidence intervals: hierarchical bootstrap. In every replicate the days are drawn
    with replacement within each day type, and the seeds of every network are also
    drawn with replacement, which includes the variability of the initialization.
  * Paired comparisons: Diebold-Mariano test (conditional on the trained models) and
    bootstrap test of the RMSE difference, both adjusted with the procedure of Holm.
    A difference is significant only if both tests reject.
  * Per-site comparisons: Wilcoxon signed-rank test on the errors of the 16 sites.

`tables` is always a dict method -> error table with all the seeds of the method.
"""

import itertools

import numpy as np
import pandas as pd
from scipy import stats

from src.config import ALPHA
from src.evaluation import SUMS, metrics


# =============================================================================
# Point estimates
# =============================================================================

def seed_average(table):
    """
    Averages the sufficient statistics over the seeds. All of them are evaluated on the
    same entries, so that the average of `sse` gives the seed-averaged squared errors.
    """
    keys = ['n_a', 'window', 'site']
    groups = table.groupby(keys, as_index=False)
    description = [c for c in ('date', 'nonworking', 'block', 'group') if c in table]
    return groups[SUMS].mean().merge(groups[description].first(), on=keys)


def point_estimates(table):
    """Metrics of the seed-averaged errors, and dispersion of the RMSE between seeds."""
    average = seed_average(table)
    out = metrics(*(average[c].sum() for c in SUMS))
    by_seed = table.groupby('seed')[SUMS].sum()
    rmse = np.sqrt(by_seed['sse'] / by_seed['n'])
    return {**out, 'n_seeds': len(rmse), 'rmse_seed_sd': rmse.std(ddof=1) if len(rmse) > 1 else 0.0}


def rmse_by(table, columns):
    """RMSE of the seed-averaged errors for every value of the given columns."""
    sums = table.groupby([*columns, 'seed'])[['sse', 'n']].sum().groupby(columns).mean()
    return np.sqrt(sums['sse'] / sums['n'])


def rmse_by_time_of_day(table):
    """RMSE by day type and slot of the day (column 'slot')."""
    return rmse_by(table, ['nonworking', 'slot']).rename('rmse').reset_index()


# =============================================================================
# Hierarchical bootstrap
# =============================================================================

def draw_days(tables, B, rng):
    """
    Days of all the tables and number of times that each one appears in every replicate,
    (B, D). The number of days of each type (working, non-working) is preserved.
    """
    days = pd.concat([t[['date', 'nonworking']] for t in tables]).drop_duplicates('date')
    days = days.sort_values('date')
    nonworking = days['nonworking'].to_numpy()
    counts = np.zeros((B, len(days)))
    for day_type in np.unique(nonworking):
        index = np.where(nonworking == day_type)[0]
        drawn = rng.choice(index, size=(B, len(index)), replace=True)
        np.add.at(counts, (np.arange(B)[:, None], drawn), 1.0)
    return days['date'].to_numpy(), counts


def draw_seeds(n_seeds, B, rng):
    """Seeds of every replicate, (B, n_seeds). A single seed is always kept."""
    return np.zeros((B, 1), int) if n_seeds == 1 else rng.integers(0, n_seeds, size=(B, n_seeds))


def replicate_sums(table, days, counts, drawn_seeds):
    """Sufficient statistics of every replicate, averaged over its seeds: (4, B)."""
    by_day = table.groupby(['seed', 'date'])[SUMS].sum()
    sums = []
    for c in SUMS:
        # (seeds, days) matrix -> sums over the drawn days -> average over the drawn seeds
        matrix = by_day[c].unstack('date').reindex(columns=days).fillna(0.0).to_numpy()
        per_seed = counts @ matrix.T
        sums.append(np.take_along_axis(per_seed, drawn_seeds, axis=1).mean(axis=1))
    return np.array(sums)


def bootstrap(tables, B, seed=0):
    """
    Metrics of the B replicates of every method: dict method -> dict metric -> (B,). The
    days drawn are the same for all the methods (paired comparisons) and the seeds are
    independent. In the strict extrapolation, a table contains several folds (column
    'regime') with different models at different sites: the seeds of each fold are
    drawn independently and the sums of the folds are added.
    """
    rng = np.random.default_rng(seed)
    days, counts = draw_days(tables.values(), B, rng)
    replicates = {}
    for method, table in tables.items():
        total = 0.0
        for _, part in table.groupby('regime'):
            total = total + replicate_sums(part, days, counts,
                                           draw_seeds(part['seed'].nunique(), B, rng))
        replicates[method] = metrics(*total)
    return replicates


def interval(replicates):
    """Percentile interval at the level 1 - ALPHA."""
    return np.percentile(replicates, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])


def bootstrap_p_value(replicates, estimate):
    """Two-sided p-value of H0: difference = 0, from the centred replicates."""
    exceed = np.sum(np.abs(replicates - estimate) >= abs(estimate))
    return (1 + exceed) / (len(replicates) + 1)


# =============================================================================
# Tests
# =============================================================================

def diebold_mariano(loss_a, loss_b, blocks, q):
    """
    Test of equal mean squared error of two methods on the same consecutive windows.

    loss_a, loss_b : pandas Series of the mean squared error of every window
    blocks         : contiguous block (week) of every window
    q              : lag of the Newey-West variance, in windows

    The autocovariances only use pairs of windows of the same block. The statistic has the
    small-sample correction of Harvey et al. and is compared with a t distribution. A
    negative value means that A is more accurate.
    """
    d = (loss_a - loss_b).to_numpy()
    window, blocks, W = loss_a.index.to_numpy(), blocks.to_numpy(), len(d)
    e = d - d.mean()
    gamma0 = e @ e / W
    variance = gamma0
    for j in range(1, q + 1):
        pair = (blocks[j:] == blocks[:-j]) & (window[j:] - window[:-j] == j)
        variance += 2 * (1 - j / (q + 1)) * (e[j:][pair] @ e[:-j][pair]) / W
    if variance <= 0:
        variance = gamma0
    h = q + 1
    correction = np.sqrt(max((W + 1 - 2 * h + h * (h - 1) / W) / W, 1e-12))
    statistic = d.mean() / np.sqrt(variance / W) * correction
    return statistic, 2 * stats.t.sf(abs(statistic), df=W - 1)


def holm(p_values):
    """Adjusted p-values of the step-down procedure of Holm."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty(len(p))
    out[order] = np.minimum(adjusted, 1.0)
    return out


def summarize(tables, q, B):
    """
    Main summary of several methods evaluated on the same entries. Returns
      metrics : one row per method: estimates and 95% intervals (<metric>_lo, <metric>_hi);
      tests   : one row per pair (A, B): Diebold-Mariano test, RMSE difference A - B with
                its interval and bootstrap test, adjusted p-values and significance.
    """
    estimates = {m: point_estimates(t) for m, t in tables.items()}
    replicates = bootstrap(tables, B)
    rows = []
    for m in tables:
        limits = {k: interval(v) for k, v in replicates[m].items()}
        rows.append({'method': m, **estimates[m], **{f'{k}_lo': v[0] for k, v in limits.items()},
                     **{f'{k}_hi': v[1] for k, v in limits.items()}})

    windows = {}                                   # squared error of every window
    for m, t in tables.items():
        w = seed_average(t).groupby('window').agg(sse=('sse', 'sum'), n=('n', 'sum'),
                                                  block=('block', 'first'))
        windows[m] = w.assign(loss=w['sse'] / w['n'])
    tests = []
    for a, b in itertools.combinations(tables, 2):
        dm, p = diebold_mariano(windows[a]['loss'], windows[b]['loss'], windows[a]['block'], q)
        difference = replicates[a]['rmse'] - replicates[b]['rmse']
        estimate = estimates[a]['rmse'] - estimates[b]['rmse']
        low, high = interval(difference)
        tests.append({'A': a, 'B': b, 'dm': dm, 'p_dm': p, 'rmse_difference': estimate,
                      'difference_lo': low, 'difference_hi': high,
                      'p_boot': bootstrap_p_value(difference, estimate)})
    tests = pd.DataFrame(tests)
    if len(tests):
        tests['p_dm_holm'], tests['p_boot_holm'] = holm(tests['p_dm']), holm(tests['p_boot'])
        tests['significant'] = (tests['p_dm_holm'] < ALPHA) & (tests['p_boot_holm'] < ALPHA)
    return pd.DataFrame(rows), tests


def compare_sites(tables):
    """
    Wilcoxon signed-rank test of every pair of methods on the CV-RMSE of the sites, and
    number of sites at which A is more accurate than B.
    """
    errors = {}
    for m, t in tables.items():
        s = seed_average(t).groupby('site')[SUMS].sum()
        errors[m] = metrics(*(s[c] for c in SUMS))['cvrmse']
    rows = []
    for a, b in itertools.combinations(tables, 2):
        difference = errors[a] - errors[b]
        rows.append({'A': a, 'B': b, 'wins_A': int((difference < 0).sum()),
                     'n_sites': len(difference), 'p': stats.wilcoxon(difference).pvalue})
    out = pd.DataFrame(rows)
    return out.assign(p_holm=holm(out['p']))


def relocation_penalty(tables, B, reference='IDW', seed=0):
    """
    Penalty of predicting at a never-observed site (Table 9): Delta = RMSE(new sites) -
    RMSE(fixed sites) of every method, and its difference with respect to IDW, with their
    bootstrap intervals. The days are common to the methods and to both groups of sites;
    the seeds of a method are common to both groups, since the models are the same.
    """
    rng = np.random.default_rng(seed)
    days, counts = draw_days(tables.values(), B, rng)
    delta, replicates = {}, {}
    for m, t in tables.items():
        drawn = draw_seeds(t['seed'].nunique(), B, rng)
        groups = {g: t[t['group'] == g] for g in ('new', 'fixed')}
        rmse = {g: point_estimates(part)['rmse'] for g, part in groups.items()}
        rep = {g: metrics(*replicate_sums(part, days, counts, drawn))['rmse']
               for g, part in groups.items()}
        delta[m], replicates[m] = rmse['new'] - rmse['fixed'], rep['new'] - rep['fixed']
    rows = []
    for m in tables:
        excess, excess_rep = delta[m] - delta[reference], replicates[m] - replicates[reference]
        low, high = interval(excess_rep)
        rows.append({'method': m, 'delta': delta[m], 'excess': excess, 'excess_lo': low,
                     'excess_hi': high, 'p_boot': bootstrap_p_value(excess_rep, excess)})
    out = pd.DataFrame(rows)
    others = out['method'] != reference
    out.loc[others, 'p_boot_holm'] = holm(out.loc[others, 'p_boot'])
    return out
