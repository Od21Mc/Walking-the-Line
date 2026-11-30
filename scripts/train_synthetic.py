"""Train a binary RW-in Transformer on two disjoint synthetic partitions.

No dataset files or model checkpoints are read or written.
"""
from __future__ import annotations

import numpy as np

from walking_the_line.data import SequenceBatch
from walking_the_line.training import TrainingConfig, fit_binary_model


def example_partition(seed: int, count: int = 20) -> SequenceBatch:
    rng = np.random.RandomState(seed)
    steps, measurements = 5, 6
    values = rng.randn(count, steps, measurements).astype(np.float32)
    presence = (rng.rand(count, steps, measurements) > 0.4).astype(np.float32)
    values[presence == 0] = np.nan
    labels = (rng.rand(count, steps) > 0.5).astype(np.float32)
    valid = np.ones((count, steps), dtype=np.float32)
    positions = np.broadcast_to(np.arange(1, steps + 1), (count, steps)).copy()
    return SequenceBatch(values, presence, labels, valid, positions)


def main() -> None:
    fit = example_partition(31)
    stop = example_partition(32, count=12)
    result = fit_binary_model(fit, stop, seed=7, config=TrainingConfig(epochs=2, patience=2, batch_size=8, d_ff=64))
    predictions = result.predict_proba(stop)
    print("Walk connections:", tuple(result.mask.shape))
    print("Stopping checkpoint epoch:", result.best_epoch)
    print("Prediction shape:", predictions.shape)


if __name__ == "__main__":
    main()
