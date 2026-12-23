"""
The three experiments of the paper. Each function processes one variable and only stores
error tables; the statistics are computed afterwards (src/summary.py).

  joint     (Sections 4.2.5 and 5.1) networks and baselines trained with the 16 sites and
            evaluated on the test weeks: 30-min windows with n_a = 4..12, and
            windows of 2, 6 and 24 h with n_a = 4;
  strict    (Sections 4.2.6 and 5.2) four folds: networks and spatial interpolators
            fitted without the sites of the fold, which are the only targets;
  external  (Sections 4.2.7 and 5.3) models of the joint experiment evaluated, without
            retraining, on the relocated window.
"""

import os

import numpy as np
import pandas as pd

from src import storage as S
from src.baselines import fit_baselines
from src.config import ARCHITECTURES, FOLDS, HISTORY, RESIDUAL, SLOT_MINUTES, SPATIAL
from src.evaluation import error_table, inference_time, merge_slots, validation_error
from src.preparation import gap_set, prepare
from src.training import build_network, network_predictor, train_network

DAY_MINUTES = 1440


def store_errors(prep, args, experiment, method, seed, predict, set_names):
    """Evaluates a method on the sets that are not stored yet."""
    for set_name in set_names:
        path = S.errors_path(args.out, experiment, prep.var, method, set_name, seed, prep.regime)
        if os.path.exists(path):
            continue
        if set_name == gap_set(DAY_MINUTES):
            # 24-h windows: also stored by half-hour of the day (Figure 6, bottom row)
            slots = error_table(prep, set_name, predict, SLOT_MINUTES)
            S.save_errors(slots, S.errors_path(args.out, experiment, prep.var, method, 'slots',
                                               seed, prep.regime), method, seed, prep.regime)
            table = merge_slots(slots)
        else:
            table = error_table(prep, set_name, predict)
        if len(prep.held_out):                    # strict regime: held-out sites only
            table = table[table['site'].isin(prep.held_out)]
        S.save_errors(table, path, method, seed, prep.regime)


def all_stored(prep, args, experiment, method, seed, set_names):
    return all(os.path.exists(S.errors_path(args.out, experiment, prep.var, method, name, seed,
                                            prep.regime)) for name in set_names)


def run_baselines(prep, args, experiment, set_names, names=SPATIAL):
    """Fits, evaluates and stores the baselines."""
    todo = [n for n in names
            if not all_stored(prep, args, experiment, n, S.DETERMINISTIC, set_names)]
    for name, model, info in fit_baselines(prep, todo):
        info['inference_s'] = inference_time(prep, model.predict)
        S.save_run(args.out, experiment, prep.var, name, S.DETERMINISTIC, prep.regime, info)
        store_errors(prep, args, experiment, name, S.DETERMINISTIC, model.predict, set_names)
        params = ', '.join(f'{k} = {p:.4g}' if isinstance(p, float) else f'{k} = {p}'
                           for k, p in info['params'].items())
        print(f'    {name}: validation CV-RMSE {info["val_cvrmse"]:.2f} %  {params}', flush=True)


def run_network(prep, args, experiment, architecture, seed, set_names):
    """Trains one network (unless its run is stored), evaluates it and stores its errors."""
    location = (args.out, experiment, prep.var, architecture, seed, prep.regime)
    is_trained = os.path.exists(S.run_path(*location))
    if is_trained and all_stored(prep, args, experiment, architecture, seed, set_names):
        return
    model = build_network(prep, architecture, seed)
    predict = network_predictor(model)
    if is_trained:
        model.load_weights(S.weights_path(*location))
    else:
        history, elapsed = train_network(model, prep, architecture, seed,
                                         S.weights_path(*location), args.epochs)
        pd.DataFrame(history).to_csv(S.history_path(*location), index=False)
        info = {'val_cvrmse': validation_error(prep, predict), 'train_s': elapsed,
                'epochs': len(history['val_loss']),
                'best_epoch': int(np.argmin(history['val_loss'])) + 1,
                'inference_s': inference_time(prep, predict)}
        S.save_run(*location, info)
        print(f'    {architecture}, seed {seed}: {info["epochs"]} epochs, '
              f'{elapsed / 60:.1f} min, validation CV-RMSE {info["val_cvrmse"]:.2f} %', flush=True)
    store_errors(prep, args, experiment, architecture, seed, predict, set_names)


def run_networks(prep, args, experiment, set_names):
    """The four networks with all their random seeds. Every training is used."""
    for architecture in ARCHITECTURES:
        for seed in args.seeds:
            run_network(prep, args, experiment, architecture, seed, set_names)


# =============================================================================
# Experiments
# =============================================================================

def joint(var, args):
    """Joint spatiotemporal interpolation."""
    prep = prepare(var, args.data, args.out)
    set_names = ['test'] + [gap_set(minutes) for minutes in prep.cfg.gap_windows]
    run_baselines(prep, args, 'joint', set_names, SPATIAL + HISTORY)
    # The residual interpolators are only evaluated on the 30-min windows (Table 6)
    run_baselines(prep, args, 'joint', ['test'], RESIDUAL)
    run_networks(prep, args, 'joint', set_names)


def strict(var, args):
    """Strict spatial extrapolation. The baselines are refitted for every fold."""
    for fold in FOLDS:
        print(f'  fold {fold}', flush=True)
        prep = prepare(var, args.data, args.out, fold)
        run_baselines(prep, args, 'strict', ['test'])
        run_networks(prep, args, 'strict', ['test'])


def external(var, args):
    """External test on the relocated layout. It requires the joint experiment."""
    prep = prepare(var, args.data, args.out)
    run_baselines(prep, args, 'external', ['ext'])
    for architecture in ARCHITECTURES:
        for seed in args.seeds:
            if all_stored(prep, args, 'external', architecture, seed, ['ext']):
                continue
            model = build_network(prep, architecture, seed)
            model.load_weights(S.weights_path(args.out, 'joint', var, architecture, seed,
                                              prep.regime))
            store_errors(prep, args, 'external', architecture, seed, network_predictor(model),
                         ['ext'])
        print(f'    {architecture}: {len(args.seeds)} networks evaluated', flush=True)
