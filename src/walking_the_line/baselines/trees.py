"""Historical histogram-gradient-boosted and LightGBM classifiers."""
from __future__ import annotations

import json
from itertools import product
from math import prod

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score


HGB_SPACE = dict(learning_rate=[0.03, 0.06, 0.1], max_leaf_nodes=[15, 31, 63, 127], min_samples_leaf=[20, 50, 100, 200], l2_regularization=[0.0, 0.1, 1.0, 10.0], max_iter=[300, 600, 1000], max_features=[0.5, 1.0])
LGBM_SPACE = dict(n_estimators=[300, 600, 1200], learning_rate=[0.02, 0.05, 0.1], num_leaves=[15, 31, 63, 127], min_child_samples=[10, 20, 50, 100], colsample_bytree=[0.3, 0.5, 0.8], subsample=[0.7, 0.9, 1.0], reg_lambda=[0.0, 1.0, 10.0], pos_scale=["none", "sqrt"])


def make_tree(kind: str, params: dict, seed: int, training_labels: np.ndarray):
    """Construct a tree model with the current historical-baseline settings."""
    arguments = dict(params)
    if kind == "HGB":
        try:
            return HistGradientBoostingClassifier(**arguments, early_stopping=False, random_state=seed)
        except TypeError:
            arguments.pop("max_features", None)
            return HistGradientBoostingClassifier(**arguments, early_stopping=False, random_state=seed)
    if kind != "LGBM":
        raise ValueError(f"Unknown baseline kind: {kind}")
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise ImportError("LightGBM is optional; install with pip install '.[lightgbm]'") from exc
    scale = arguments.pop("pos_scale")
    positive_weight = 1.0 if scale == "none" else float(np.sqrt((len(training_labels) - training_labels.sum()) / max(training_labels.sum(), 1)))
    return lgb.LGBMClassifier(**arguments, subsample_freq=1, scale_pos_weight=positive_weight, random_state=seed, verbose=-1)


def sample_search_space(space: dict[str, list], trials: int, seed: int = 2027) -> list[dict]:
    """Sample distinct configurations, never exceeding the finite search space.

    Uses the seeded rejection sampler for the usual small trial budgets.
    If many combinations are requested, a finite enumeration completes the
    selection without a potentially unbounded duplicate-draw loop.
    """
    if trials < 1:
        raise ValueError("trials must be at least 1")
    if any(not values for values in space.values()):
        raise ValueError("Search-space dimensions cannot be empty")
    names = list(space)
    unique_values = [list(dict((json.dumps(value, sort_keys=True), value) for value in space[name]).values()) for name in names]
    target = min(trials, prod(map(len, unique_values)))
    rng = np.random.RandomState(seed)
    selected, seen = [], set()
    attempts = 0
    max_attempts = max(100, 30 * target)
    while len(selected) < target and attempts < max_attempts:
        attempts += 1
        params = {name: values[rng.randint(len(values))] for name, values in space.items()}
        key = json.dumps(params, sort_keys=True)
        if key not in seen:
            seen.add(key)
            selected.append(params)
    if len(selected) < target:
        for combination in product(*unique_values):
            params = dict(zip(names, combination))
            key = json.dumps(params, sort_keys=True)
            if key not in seen:
                seen.add(key)
                selected.append(params)
                if len(selected) == target:
                    break
    return selected


def tune_tree(kind: str, x_fit: np.ndarray, y_fit: np.ndarray, x_stop: np.ndarray, y_stop: np.ndarray, seed: int = 7, search_seed: int = 2027, trials: int | None = None) -> tuple[dict, list[dict]]:
    """Select hyperparameters using an early-stop set disjoint from fitting data."""
    space = HGB_SPACE if kind == "HGB" else LGBM_SPACE if kind == "LGBM" else None
    if space is None:
        raise ValueError(kind)
    limit = trials if trials is not None else 8 if kind == "HGB" else 16
    records = []
    for params in sample_search_space(space, limit, search_seed):
        model = make_tree(kind, params, seed, y_fit).fit(x_fit, y_fit)
        score = float(average_precision_score(y_stop, model.predict_proba(x_stop)[:, 1]))
        records.append({"params": params, "stop_ap": score})
    selected = max(records, key=lambda item: item["stop_ap"])['params']
    return selected, records


def ensemble_predict(kind: str, params: dict, x_fit: np.ndarray, y_fit: np.ndarray, x_predict: np.ndarray, seeds: tuple[int, ...] = (7, 13, 23)) -> np.ndarray:
    """Fit an independently seeded ensemble and return averaged probabilities."""
    probabilities = []
    for seed in seeds:
        model = make_tree(kind, params, seed, y_fit).fit(x_fit, y_fit)
        probabilities.append(model.predict_proba(x_predict)[:, 1])
    return np.mean(probabilities, axis=0)
