#!/usr/bin/env python3
"""
Spatiotemporal reconstruction of indoor environmental quality variables from a real
distributed network of electrically autonomous sensors using deep learning.

This is the only script of the repository. It runs the complete study, from the data to the
tables and figures of the paper:

    python main.py

Stages, in order:

    preprocess  curated 1-min data set from the raw records. It is skipped if the curated
                files are already in the data folder;
    joint       joint spatiotemporal interpolation (Section 5.1)
    strict      strict spatial extrapolation (Section 5.2)
    external    external test on the relocated layout (Section 5.3)
    report      statistics, tables and figures

The networks are initialized with random seeds, drawn in the first execution and stored in
results/seeds.json. Finished runs are stored and never repeated: after an interruption, the
same command resumes the work. The complete execution trains 300 networks of 7 to 10 min each
on an NVIDIA Titan V. To run several processes at once, launch one per variable and then the
report:

    python main.py --variables T   --stages joint strict external &
    python main.py --variables RH  --stages joint strict external &
    python main.py --variables CO2 --stages joint strict external &
    wait
    python main.py --stages report

Quick check of the installation, with meaningless results (2 epochs, 1 seed):

    python main.py --quick
"""

import argparse
import os
import time

# Only the warnings and errors of TensorFlow are printed. It must precede its import
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

from src.config import BOOTSTRAP_REPLICATES, N_SEEDS, TRAINING, VARIABLES
from src.preprocessing import curated_paths, preprocess
from src.storage import random_seeds

STAGES = ('preprocess', 'joint', 'strict', 'external', 'report')


def parse_arguments():
    parser = argparse.ArgumentParser(
        description='Runs the complete study of the paper',
        epilog='See the header of main.py for the description of the stages.')
    parser.add_argument('--stages', nargs='+', choices=STAGES, default=STAGES)
    parser.add_argument('--variables', nargs='+', choices=tuple(VARIABLES),
                        default=tuple(VARIABLES))
    parser.add_argument('--data', default='data', help='data folder (default: data)')
    parser.add_argument('--out', default=None, help='results folder (default: results)')
    parser.add_argument('--quick', action='store_true',
                        help='functional test: 1 seed, 2 epochs, output in results_quick')
    args = parser.parse_args()

    # Settings of the paper, or reduced settings of the functional test
    args.epochs = 2 if args.quick else TRAINING['max_epochs']
    args.replicates = 200 if args.quick else BOOTSTRAP_REPLICATES
    args.out = args.out or ('results_quick' if args.quick else 'results')
    # Random seeds, stored in the results folder (see src/storage.py)
    args.seeds = random_seeds(args.out, 1 if args.quick else N_SEEDS)
    return args


def main():
    args = parse_arguments()
    start = time.time()

    # The preprocessing only runs if the curated files are missing
    if 'preprocess' in args.stages:
        if all(os.path.exists(path) for path in curated_paths(args.data).values()):
            print('preprocess: curated files found, nothing to do')
        else:
            print('preprocess')
            preprocess(args.data)

    # Experiments: training, evaluation and storage of the error tables
    experiments = [s for s in ('joint', 'strict', 'external') if s in args.stages]
    if experiments:
        # Imported here because the other stages do not need TensorFlow
        from src import experiments as E
        from src.training import setup_tensorflow
        setup_tensorflow()
        for label in args.variables:
            for name in experiments:
                print(f'{name} | {label}', flush=True)
                getattr(E, name)(VARIABLES[label], args)

    # Statistics, tables and figures
    if 'report' in args.stages:
        from src.report import write_report
        from src.summary import summarize_variable
        for label in args.variables:
            print(f'report | {label}', flush=True)
            summarize_variable(label, args)
        write_report(args.variables, args)
        print(f'Tables and figures in {os.path.join(args.out, "paper")}')

    print(f'Finished in {(time.time() - start) / 3600:.2f} h')


if __name__ == '__main__':
    main()
