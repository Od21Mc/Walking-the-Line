"""Fit historical HGB and LightGBM using user-provided, disjoint sequence sets.

No dataset download, hard-coded split or score export is performed.
"""
from __future__ import annotations

import argparse
import numpy as np
from walking_the_line.data import load_prepared_npz, robust_stats
from walking_the_line.baselines import causal_state, always_present_columns, tabular_history_features, tune_tree


def as_packed(batch, position_mode):
    if position_mode == 'age' and batch.age is None:
        raise ValueError("'age' array is required when position_mode='age'")
    return dict(vals=batch.values, pres=batch.presence, valid=batch.valid, win=batch.positions, age=batch.age if batch.age is not None else batch.positions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', required=True, help='Fitting sequence .npz')
    parser.add_argument('--stop', required=True, help='Independent early-stopping .npz')
    parser.add_argument('--position-mode', required=True, choices=('age', 'window'))
    parser.add_argument('--kind', choices=('HGB', 'LGBM'), default='HGB')
    parser.add_argument('--trials', type=int, default=None)
    args = parser.parse_args()
    fit = load_prepared_npz(args.fit)
    stop = load_prepared_npz(args.stop)
    if fit.values.shape[-1] != stop.values.shape[-1]:
        raise ValueError('Fitting and stopping sets have different feature counts')
    med, mad = robust_stats(fit.values, fit.presence)
    pf, ps = as_packed(fit, args.position_mode), as_packed(stop, args.position_mode)
    stable = always_present_columns(pf)
    x_fit = tabular_history_features(pf, causal_state(pf, med, mad), args.position_mode, stable)
    x_stop = tabular_history_features(ps, causal_state(ps, med, mad), args.position_mode, stable)
    y_fit, y_stop = fit.labels[fit.valid > .5].astype(int), stop.labels[stop.valid > .5].astype(int)
    parameters, _ = tune_tree(args.kind, x_fit, y_fit, x_stop, y_stop, trials=args.trials)
    print(f'{args.kind} selected hyperparameters: {parameters}')
    print('No evaluation report or training data has been written.')


if __name__ == '__main__':
    main()
