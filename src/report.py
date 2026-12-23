"""
Tables and figures of the paper, from the files of <out>/summary/.

Output, in <out>/paper/:
  table_03_folds.csv             spatial folds
  table_04_hyperparameters.csv   selected hyperparameters of the baselines
  table_06_joint.csv             joint interpolation
  table_07_strict.csv            strict spatial extrapolation
  table_08_strict_groups.csv     strict extrapolation by height band and convex hull
  table_09_external.csv          external test on the relocated layout
  table_10_cost.csv              computational cost
  residual_kriging_gain.csv      share of the gain over kriging (text of Section 5.1)
  daily_profiles.pdf, gap_length.pdf, time_of_day.pdf, density.pdf

The remaining tables of the paper describe the sensors and the protocol (src/config.py), and
the remaining figures are drawings.
"""

import json
import logging
import os
import shutil
import subprocess

import matplotlib
matplotlib.use('Agg')                      # no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from src import storage as S
from src.config import (ALPHA, ARCHITECTURES, LOCAL_TZ, PROTOCOL, REFERENCE_N_A,
                        VARIABLES)
from src.preparation import load_data
from src.preprocessing import HOLIDAYS
from src.summary import describe_sites, summary_path

# Names and order of the methods in the tables of the paper
NAMES = {'DeepONet-FFNN': 'DeepONet-FFNN', 'FC-FFNN': 'FC-FFNN', 'DeepONet-GCNN': 'DeepONet-GCNN',
         'FC-GCNN': 'FC-GCNN', 'Kriging': 'Kriging', 'IDW': 'IDW', 'ActiveMean': 'Active mean',
         'ResidualKriging': 'Residual kriging', 'ResidualIDW': 'Residual IDW', 'Ridge': 'Ridge',
         'LinearTime': 'Linear in time', 'Persistence': 'Persistence'}
DECIMALS = {'T': 2, 'RH': 2, 'CO2': 1}
UNITS = {'T': 'degC', 'RH': '%', 'CO2': 'ppm'}


def read(args, name):
    return pd.read_csv(summary_path(args.out, name))


def joint_metrics(args, label):
    """Metrics of the joint experiment for 30-min windows and n_a = 4."""
    metrics = read(args, f'joint_{label}_metrics')
    return metrics[metrics['n_a'] == REFERENCE_N_A]


def with_interval(value, low, high, decimals):
    """'0.49 [0.37, 0.64]'"""
    return f'{value:.{decimals}f} [{low:.{decimals}f}, {high:.{decimals}f}]'


def rmse_column(metrics, decimals):
    """Column 'RMSE [95% interval]', indexed by method."""
    m = metrics.set_index('method')
    return pd.Series({i: with_interval(r['rmse'], r['rmse_lo'], r['rmse_hi'], decimals)
                      for i, r in m.iterrows()})


def write_table(args, name, columns, methods=None):
    """Writes a table given as a dict column -> Series; rows in the order of the paper."""
    table = pd.DataFrame(columns)
    if methods is not None:
        table = table.reindex([m for m in methods if m in table.index]).rename(index=NAMES)
    table.to_csv(os.path.join(args.out, 'paper', f'{name}.csv'))


# =============================================================================
# Tables
# =============================================================================

def table_folds(args):
    """Table 3."""
    sites = describe_sites(args)
    sites = sites[sites['fold'] > 0].sort_values(['fold', 'site'])
    sites[['fold', 'label', 'z', 'inside_hull']].to_csv(
        os.path.join(args.out, 'paper', 'table_03_folds.csv'), index=False)


def table_hyperparameters(args, labels):
    """Table 4, for the joint experiment."""
    columns = {}
    for v in labels:
        column = {}
        for method in ('IDW', 'Kriging', 'Ridge'):
            with open(S.run_path(args.out, 'joint', VARIABLES[v], method, S.DETERMINISTIC,
                                 'joint')) as f:
                params = json.load(f)['params']
            column.update({f'{method}: {k}': p for k, p in params.items() if k != 'cost'})
        columns[v] = pd.Series(column)
    write_table(args, 'table_04_hyperparameters', columns)


def table_joint(args, labels):
    """Table 6: 30-min windows, n_a = 4."""
    columns = {}
    for v in labels:
        m = joint_metrics(args, v)
        columns[f'{v} RMSE ({UNITS[v]})'] = rmse_column(m, DECIMALS[v])
        columns[f'{v} MAE'] = m.set_index('method')['mae'].round(DECIMALS[v])
    write_table(args, 'table_06_joint', columns, NAMES)


def table_strict(args, labels):
    """
    Table 7. W is the number of sites at which the method is more accurate than IDW; '*'
    marks the methods that are significantly less accurate (Wilcoxon test).
    """
    columns = {}
    for v in labels:
        columns[f'{v} RMSE ({UNITS[v]})'] = rmse_column(
            read(args, f'strict_{v}_metrics'), DECIMALS[v])
        wins = {}
        for t in read(args, f'strict_sites_{v}').query("A == 'IDW' or B == 'IDW'").itertuples():
            method, w = (t.A, t.wins_A) if t.B == 'IDW' else (t.B, t.n_sites - t.wins_A)
            wins[method] = f'{w}*' if t.p_holm < ALPHA and w < t.n_sites / 2 else str(w)
        columns[f'{v} W'] = pd.Series(wins)
    write_table(args, 'table_07_strict', columns, NAMES)


def table_strict_groups(args, labels):
    """Table 8: kriging, FC-GCNN and DeepONet-FFNN."""
    rows = {('band', 'low'): 'z < 1 m', ('band', 'mid'): '1 <= z < 2 m',
            ('band', 'high'): 'z >= 2 m',
            ('inside_hull', 'True'): 'Inside hull', ('inside_hull', 'False'): 'Outside hull'}
    columns = {}
    for v in labels:
        g = read(args, f'strict_groups_{v}').set_index(['by', 'value'])
        for method in ('Kriging', 'FC-GCNN', 'DeepONet-FFNN'):
            column = g[g['method'] == method]['rmse'].round(DECIMALS[v])
            columns[f'{v} {method}'] = pd.Series({name: column.get(k) for k, name in rows.items()})
    write_table(args, 'table_08_strict_groups', columns)


def table_external(args, labels):
    """Table 9. '*': significant penalty (bootstrap test adjusted by Holm)."""
    columns = {}
    for v in labels:
        m, d = read(args, f'external_{v}_metrics'), DECIMALS[v]
        for group in ('fixed', 'new'):
            columns[f'{v} {group} sites ({UNITS[v]})'] = rmse_column(m[m['group'] == group], d)
        columns[f'{v} penalty - penalty of IDW'] = pd.Series({
            p.method: with_interval(p.excess, p.excess_lo, p.excess_hi, d)
            + ('*' if p.p_boot_holm < ALPHA else '')
            for p in read(args, f'external_penalty_{v}').itertuples() if p.method != 'IDW'})
    write_table(args, 'table_09_external', columns,
                [m for m in NAMES if m in (*ARCHITECTURES, 'Kriging', 'IDW')])


def table_cost(args, labels):
    """
    Table 10. Networks: median number of epochs, mean training time and their [range] over
    all the runs. Baselines: time to evaluate their candidates on the validation week.
    The times depend on the hardware.
    """
    runs = pd.concat([read(args, f'runs_{v}') for v in labels])
    rows = {}
    for method, r in runs.groupby('method'):
        network = method in ARCHITECTURES
        minutes = r['train_s'] / 60
        rows[method] = {
            'Epochs': f"{r['epochs'].median():.0f} [{r['epochs'].min()}, {r['epochs'].max()}]"
            if network else '--',
            'Training': with_interval(minutes.mean(), minutes.min(), minutes.max(), 1) + ' min'
            if network else f"{r['train_s'].mean():.2f} s",
            'Inference (ms)': f"{1000 * r['inference_s'].mean():.3f}"}
    write_table(args, 'table_10_cost', pd.DataFrame(rows).T, NAMES)


def table_residual_gain(args, labels):
    """
    Section 5.1, residual interpolators: share of the gain of the networks over kriging
    that is recovered by residual kriging, and reduction with respect to the latter.
    """
    rows = []
    for v in labels:
        rmse = joint_metrics(args, v).set_index('method')['rmse']
        k, rk = rmse['Kriging'], rmse['ResidualKriging']
        for m in ('DeepONet-FFNN', 'FC-FFNN'):
            rows.append({'variable': v, 'network': m,
                         'reduction vs kriging (%)': 100 * (1 - rmse[m] / k),
                         'recovered by residual kriging (%)': 100 * (k - rk) / (k - rmse[m]),
                         'reduction vs residual kriging (%)': 100 * (1 - rmse[m] / rk)})
    pd.DataFrame(rows).round(1).to_csv(
        os.path.join(args.out, 'paper', 'residual_kriging_gain.csv'), index=False)


# =============================================================================
# Figures
# =============================================================================

TITLES = {'T': r'T ($^{\circ}$C)', 'RH': r'RH (\%)', 'CO2': r'CO$_2$ (ppm)'}
STYLE = {'DeepONet-FFNN': dict(color='#1f4e9c', marker='o', ls='-'),
         'FC-FFNN': dict(color='#4f9bd9', marker='s', ls='-'),
         'DeepONet-GCNN': dict(color='#7a3e9d', marker='^', ls='-'),
         'FC-GCNN': dict(color='#c06bd1', marker='v', ls='-'),
         'Kriging': dict(color='#2e7d32', marker='D', ls='--'),
         'IDW': dict(color='#8bc34a', marker='x', ls='--'),
         'Ridge': dict(color='#ef6c00', marker='*', ls=':'),
         'LinearTime': dict(color='#c62828', marker='P', ls='-.'),
         'Persistence': dict(color='#ef9a9a', marker='X', ls='-.')}
WIDTH = 6.53               # inches
FONT_SIZE = 12


def setup_matplotlib():
    """Computer Modern font: through LaTeX if it is installed, otherwise the version of the
    font distributed with Matplotlib."""
    logging.getLogger('fontTools').setLevel(logging.ERROR)      # harmless messages
    plt.rcParams.update({'font.size': FONT_SIZE, 'axes.titlesize': FONT_SIZE,
                         'legend.fontsize': FONT_SIZE, 'font.family': 'serif', 'axes.grid': True,
                         'grid.alpha': 0.3, 'pdf.fonttype': 42, 'legend.handlelength': 1.6,
                         'legend.columnspacing': 1.0, 'legend.handletextpad': 0.4})
    # The LaTeX engine of Matplotlib needs the package cm-super (file type1ec.sty)
    has_latex = bool(shutil.which('latex') and shutil.which('kpsewhich') and subprocess.run(
        ['kpsewhich', 'type1ec.sty'], capture_output=True, text=True).stdout.strip())
    if has_latex:
        plt.rcParams.update({'text.usetex': True, 'font.serif': ['Computer Modern Roman']})
    else:
        plt.rcParams.update({'font.serif': ['cmr10'], 'mathtext.fontset': 'cm',
                             'axes.formatter.use_mathtext': True, 'axes.unicode_minus': False})
        TITLES['RH'] = 'RH (%)'


def new_figure(labels, rows, height):
    """Figure with one column per variable."""
    return plt.subplots(rows, len(labels), figsize=(WIDTH, height), squeeze=False, sharex=True)


def log_axis(ax):
    """Logarithmic vertical axis with plain labels at 1, 2 and 5 times powers of ten."""
    ax.set_yscale('log')
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y:g}'))
    ax.yaxis.set_minor_formatter(NullFormatter())


def save_figure(args, fig, ax, name, columns, bottom):
    """Common legend below the panels, in the given fraction of the height, and PDF file."""
    fig.tight_layout(rect=(0, bottom, 1, 1))
    fig.legend(*ax.get_legend_handles_labels(), loc='lower center', ncol=columns, frameon=False)
    fig.savefig(os.path.join(args.out, 'paper', f'{name}.pdf'))
    plt.close(fig)


def plot_with_intervals(ax, x, d, method, **style):
    """RMSE against x with its 95% intervals."""
    errors = [d['rmse'] - d['rmse_lo'], d['rmse_hi'] - d['rmse']]
    ax.errorbar(x, d['rmse'], yerr=errors, label=NAMES[method], lw=1.1, **STYLE[method], **style)


def figure_daily_profiles(args, labels, slot=15):
    """
    Room mean of the readings by time of day (15-min slots) in the main window: mean and
    standard deviation over the days of each type. As in the published figure, the
    local holiday of 4 March is included in the non-working days.
    """
    arr, cal, _ = load_data(args.data)
    is_main = np.asarray(arr.grid_utc < pd.Timestamp(PROTOCOL.relocation_utc, tz='UTC'))
    main = is_main & arr.time_valid
    local = arr.grid_utc[main].tz_convert(LOCAL_TZ)
    holiday = np.isin(local.strftime('%Y-%m-%d'), HOLIDAYS)
    fig, axes = new_figure(labels, 1, 3.3)
    for ax, v in zip(axes[0], labels):
        room = pd.DataFrame({'y': np.nanmean(arr.Y[VARIABLES[v]][main], axis=1), 'date': local.date,
                             'hour': ((local.hour * 60 + local.minute) // slot + 0.5) * slot / 60,
                             'nonworking': (cal['nonworking'][main] > 0) | holiday})
        by_day = room.groupby(['nonworking', 'date', 'hour'])['y'].mean()
        profile = by_day.groupby(['nonworking', 'hour']).agg(['mean', 'std'])
        for nonworking, name, color in ((False, 'Working days', '#1f4e79'),
                                        (True, 'Non-working days', '#c55a11')):
            p = profile.loc[nonworking]
            ax.fill_between(p.index, p['mean'] - p['std'], p['mean'] + p['std'], color=color,
                            alpha=0.18, lw=0)
            ax.plot(p.index, p['mean'], color=color, lw=1.6, label=name)
        ax.set(xlim=(0, 24), xticks=range(0, 25, 6), xlabel='Local time (h)', title=TITLES[v])
    save_figure(args, fig, axes[0, 0], 'daily_profiles', 2, 0.09)


def figure_gap_length(args, labels):
    """RMSE against the length of the gap (n_a = 4)."""
    fig, axes = new_figure(labels, 1, 3.7)
    for ax, v in zip(axes[0], labels):
        m = read(args, f'gap_{v}_metrics').sort_values('gap_min')
        for method in ('DeepONet-FFNN', 'FC-FFNN', 'Kriging', 'LinearTime', 'Persistence'):
            d = m[m['method'] == method]
            plot_with_intervals(ax, d['gap_min'] / 60, d, method, ms=4, capsize=2)
        ax.set_xscale('log')
        ax.set_xticks([0.5, 2, 6, 24], ['0.5', '2', '6', '24'])
        ax.set(xlabel=r'Gap length $\Delta t$ (h)', title=TITLES[v])
        log_axis(ax)
    axes[0, 0].set_ylabel('RMSE')
    save_figure(args, fig, axes[0, 0], 'gap_length', 3, 0.17)


def figure_density(args, labels):
    """RMSE against the number of active sensors (30-min windows)."""
    methods = ('DeepONet-FFNN', 'FC-FFNN', 'DeepONet-GCNN', 'FC-GCNN', 'Kriging', 'IDW', 'Ridge')
    offsets = np.linspace(-0.24, 0.24, len(methods))        # the intervals do not overlap
    fig, axes = new_figure(labels, 1, 3.7)
    for ax, v in zip(axes[0], labels):
        m = read(args, f'joint_{v}_metrics').sort_values('n_a')
        for offset, method in zip(offsets, methods):
            d = m[m['method'] == method]
            plot_with_intervals(ax, d['n_a'] + offset, d, method, ms=3, capsize=1.5, elinewidth=0.8)
        ax.set(xticks=range(4, 13, 2), xlabel=r'Active sensors $n_a$', title=TITLES[v])
        log_axis(ax)
    axes[0, 0].set_ylabel('RMSE')
    save_figure(args, fig, axes[0, 0], 'density', 4, 0.17)


def figure_time_of_day(args, labels):
    """RMSE by half-hour of the day: gaps of 30 min (top) and 24 h (bottom)."""
    fig, axes = new_figure(labels, 2, 6.4)
    for column, v in zip(axes.T, labels):
        d = read(args, f'time_of_day_{v}').sort_values('slot')
        for ax, gap in zip(column, (PROTOCOL.window_minutes, 1440)):
            for method in ('DeepONet-FFNN', 'FC-FFNN', 'Kriging', 'LinearTime'):
                for nonworking, ls in ((False, '-'), (True, ':')):
                    s = d[(d['method'] == method) & (d['gap_min'] == gap)
                          & (d['nonworking'] == nonworking)]
                    ax.plot((s['slot'] + 0.5) / 2, s['rmse'], ls=ls, lw=0.9 if nonworking else 1.1,
                            color=STYLE[method]['color'],
                            label=None if nonworking else NAMES[method])
            ax.set(xlim=(0, 24), xticks=range(0, 25, 6))
            log_axis(ax)
        column[0].set_title(TITLES[v])
        column[1].set_xlabel('Local time (h)')
    for ax, gap in zip(axes[:, 0], ('30 min', '24 h')):
        ax.set_ylabel(rf'RMSE, $\Delta t$ = {gap}')
    save_figure(args, fig, axes[0, 0], 'time_of_day', 4, 0.06)


def write_report(labels, args):
    """All the tables and figures of the paper, for the given variables."""
    os.makedirs(os.path.join(args.out, 'paper'), exist_ok=True)
    setup_matplotlib()
    table_folds(args)
    for function in (table_hyperparameters, table_joint, table_strict, table_strict_groups,
                     table_external, table_cost, table_residual_gain, figure_daily_profiles,
                     figure_gap_length, figure_density, figure_time_of_day):
        function(args, labels)
