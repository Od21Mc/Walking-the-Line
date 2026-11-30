"""Dataset-neutral padded sequences and the four-channel neural input.

Data conversion and target construction are external to this package.
The observations in each sequence must be ordered and causally available.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class SequenceBatch:
    """A group of independently padded sequences.

    ``values`` and ``presence`` have shape ``(N, T, D)``. ``labels``,
    ``valid`` and ``positions`` have shape ``(N, T)``; optional ``age``
    has the same shape. Valid slots form a contiguous prefix of each row.

    The presence and validity indicators are binary. Observed values must
    be finite; unobserved values must be NaN at valid slots. Padding has
    zero presence and may use NaN or zero numeric placeholders. All labels
    must be finite; those at padded slots are ignored by the training loss.
    The contract does not prescribe dataset-specific targets.
    """

    values: np.ndarray
    presence: np.ndarray
    labels: np.ndarray
    valid: np.ndarray
    positions: np.ndarray
    age: np.ndarray | None = None

    def validate(self) -> None:
        """Reject inconsistent shapes, indicators and measurement availability."""
        values = np.asarray(self.values)
        presence = np.asarray(self.presence)
        labels = np.asarray(self.labels)
        valid = np.asarray(self.valid)
        positions = np.asarray(self.positions)

        if values.ndim != 3 or presence.shape != values.shape:
            raise ValueError("values and presence must have identical 3D shapes")
        if values.shape[0] == 0 or values.shape[1] == 0 or values.shape[2] == 0:
            raise ValueError("The sequence dimensions must be nonempty")
        if any(array.shape != values.shape[:2] for array in (labels, valid, positions)):
            raise ValueError("labels, valid and positions must match the first two axes of values")
        if self.age is not None and np.asarray(self.age).shape != valid.shape:
            raise ValueError("age must match the valid-mask shape")

        if np.any(valid.sum(axis=1) == 0):
            raise ValueError("Each sequence needs at least one valid position")
        if not np.all(np.isin(valid, (0, 1))):
            raise ValueError("valid must contain only 0 and 1")
        if np.any(np.diff(valid.astype(np.int8), axis=1) > 0):
            raise ValueError("valid positions must form a contiguous prefix")
        if not np.all(np.isin(presence, (0, 1))):
            raise ValueError("presence must contain only 0 and 1")
        if np.any(presence[valid == 0] != 0):
            raise ValueError("Padded positions cannot contain observed measurements")

        observed = presence == 1
        if not np.all(np.isfinite(values[observed])):
            raise ValueError("Observed measurements must be finite")
        missing_real = (presence == 0) & (valid[:, :, None] == 1)
        if not np.all(np.isnan(values[missing_real])):
            raise ValueError("Unobserved measurements at valid steps must be NaN")
        padding_values = values[valid == 0]
        if not np.all(np.isnan(padding_values) | (padding_values == 0)):
            raise ValueError("Padded measurements must be NaN or zero")

        real = valid == 1
        if not np.all(np.isfinite(labels)):
            raise ValueError("Labels must be finite even at padded positions")
        if not np.all(np.isin(labels[real], (0, 1))):
            raise ValueError("Labels at valid positions must be binary")
        if not np.all(np.isfinite(positions[real])) or np.any(positions[real] < 1) or np.any(positions[real] != np.floor(positions[real])):
            raise ValueError("Positions at valid slots must be positive integers")
        if self.age is not None and not np.all(np.isfinite(np.asarray(self.age)[real])):
            raise ValueError("Age at valid positions must be finite")


def robust_stats(values: np.ndarray, presence: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit feature-wise median and MAD on the fitting observations only."""
    observed = np.where(presence > 0.5, values, np.nan)
    with np.errstate(all="ignore"):
        med = np.nanmedian(observed, axis=(0, 1))
        mad = np.nanmedian(np.abs(observed - med[None, None, :]), axis=(0, 1))
    med = np.where(np.isfinite(med), med, 0.0)
    mad = np.where(np.isfinite(mad) & (mad >= 1e-6), mad, 1.0)
    return med.astype(np.float32), mad.astype(np.float32)


def four_channel_input(values: np.ndarray, presence: np.ndarray, median: np.ndarray, mad: np.ndarray) -> np.ndarray:
    """Map measurements into four contiguous channel blocks.

    Order: scaled value, presence, consecutive-slot value difference and
    consecutive-slot presence difference. Each block has ``D`` coordinates.
    Numerical missing values become zero after scaling. Differences are
    taken between retained sequence slots, not successive observed values.
    """
    scaled = (values - median[None, None, :]) / mad[None, None, :]
    scaled = np.where(np.isfinite(scaled), scaled, 0.0).astype(np.float32)
    observed = np.nan_to_num(presence, nan=0.0).astype(np.float32)
    delta_value = np.zeros_like(scaled)
    delta_presence = np.zeros_like(observed)
    if scaled.shape[1] > 1:
        delta_value[:, 1:] = scaled[:, 1:] - scaled[:, :-1]
        delta_presence[:, 1:] = observed[:, 1:] - observed[:, :-1]
    return np.concatenate([scaled, observed, delta_value, delta_presence], axis=-1)


def load_prepared_npz(path: str) -> SequenceBatch:
    """Load externally prepared arrays without allowing pickled objects."""
    with np.load(path, allow_pickle=False) as raw:
        required = ("values", "presence", "labels", "valid", "positions")
        if any(key not in raw for key in required):
            raise ValueError(f"Required arrays: {', '.join(required)}")
        batch = SequenceBatch(
            *(np.asarray(raw[key]) for key in required),
            age=np.asarray(raw["age"]) if "age" in raw else None,
        )
    batch.validate()
    return batch
