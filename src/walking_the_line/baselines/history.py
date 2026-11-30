"""Causal, per-measurement temporal statistics for tabular tree baselines.

Each feature at step t depends on observations at steps <= t only. The
functions accept a dataset-neutral packed dictionary with arrays ``vals``,
``pres``, ``valid``, ``win`` and ``age``; they do not use neural PLE features.
"""
from __future__ import annotations

import numpy as np


def causal_state(packed: dict, median: np.ndarray, mad: np.ndarray) -> dict[str, np.ndarray]:
    """Construct observed values, carry-forward state and historical summaries.

    Numerical values use robust ``arcsinh((value - median) / MAD)`` scaling.
    Missing observations are excluded from statistics. ``since`` measures the
    number of slots since an observed value, and ``delta`` compares consecutive
    *observed* values, not consecutive padded slots.
    """
    values, presence, valid = packed["vals"], packed["pres"], packed["valid"]
    count_sequences, steps, features = values.shape
    out = {name: np.zeros((count_sequences, steps, features), np.float32) for name in ["z", "p", "delta", "locf", "mean", "mx", "mn", "cnt", "since", "dp", "have"]}
    last = np.zeros((count_sequences, features), np.float32)
    have = np.zeros((count_sequences, features), bool)
    count = np.zeros((count_sequences, features), np.float32)
    since = np.zeros((count_sequences, features), np.float32)
    totals = np.zeros((count_sequences, features), np.float32)
    mx = np.full((count_sequences, features), -np.inf, np.float32)
    mn = np.full((count_sequences, features), np.inf, np.float32)
    previous_presence = np.zeros((count_sequences, features), np.float32)
    for step in range(steps):
        active = valid[:, step, None] > 0.5
        observed = (presence[:, step] > 0.5) & active
        z = np.arcsinh((values[:, step] - median) / mad)
        z = np.where(observed & np.isfinite(z), z, 0).astype(np.float32)
        out["delta"][:, step] = np.where(observed & have, z - last, 0)
        since = np.where(observed, 0, np.where(have, since + 1, 0))
        count = count + observed
        totals = totals + np.where(observed, z, 0)
        mx = np.where(observed, np.maximum(mx, z), mx)
        mn = np.where(observed, np.minimum(mn, z), mn)
        last = np.where(observed, z, last)
        have = have | observed
        out["z"][:, step] = z
        out["p"][:, step] = observed
        out["locf"][:, step] = np.where(have, last, 0)
        out["mean"][:, step] = np.where(have, totals / np.maximum(count, 1), 0)
        out["mx"][:, step] = np.where(have, mx, 0)
        out["mn"][:, step] = np.where(have, mn, 0)
        out["cnt"][:, step] = count
        out["since"][:, step] = since
        out["have"][:, step] = have
        new_presence = observed.astype(np.float32)
        out["dp"][:, step] = np.where(active, new_presence - previous_presence, 0)
        previous_presence = np.where(active, new_presence, previous_presence)
    return out


def always_present_columns(packed: dict, threshold: float = 0.99) -> np.ndarray:
    """Columns whose fit-only observation rate exceeds the given threshold."""
    rates = (packed["pres"] * packed["valid"][..., None]).sum((0, 1)) / max(packed["valid"].sum(), 1)
    return np.where(rates > threshold)[0]


def tabular_history_features(packed: dict, state: dict[str, np.ndarray], position_mode: str, always_present: np.ndarray) -> np.ndarray:
    """Historical HGB/LightGBM input for every valid sequence position.

    The feature ordering is: current value, presence, last observed delta,
    carried value, running mean, maximum, minimum, count and steps since last
    observation (the final two omit nearly-always-present columns), then age or
    relative window position. NaN represents missing numeric information.
    """
    valid = packed["valid"] > 0.5
    have = state["have"][valid] > 0.5
    observed = state["p"][valid] > 0.5
    counts = state["cnt"][valid].copy()
    steps_since = np.where(have, state["since"][valid], np.nan)
    keep = np.ones(counts.shape[1], bool)
    keep[always_present] = False
    columns = [np.where(observed, state["z"][valid], np.nan), state["p"][valid], np.where(observed, state["delta"][valid], np.nan), np.where(have, state["locf"][valid], np.nan), np.where(have, state["mean"][valid], np.nan), np.where(have, state["mx"][valid], np.nan), np.where(have, state["mn"][valid], np.nan), counts[:, keep], steps_since[:, keep]]
    if position_mode not in {"age", "window"}:
        raise ValueError("position_mode must be 'age' or 'window'")
    position = packed["age"][valid] if position_mode == "age" else packed["win"][valid]
    columns.append(position[:, None].astype(np.float32))
    return np.concatenate(columns, axis=1).astype(np.float32)
