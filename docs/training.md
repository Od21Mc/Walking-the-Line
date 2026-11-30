# Binary model training

The `training.py` module exposes a small, dataset-neutral fitting interface for inspecting changes to the RW-in encoder. It uses the four-channel input and fixed walk-defined support described in [architecture.md](architecture.md). It does not contain dataset-specific target construction, segmentation or publication metrics.

## Inputs and fitting boundaries

Prepare two `SequenceBatch` objects with matching semantic measurement columns and padded sequence length. Each batch contains ordered values, binary observation indicators, a user-defined binary label per valid position, a contiguous validity mask and one-based ordinal positions. Prepare the partitions **by independent subject**, before fitting any transformation. See [data_contract.md](data_contract.md) for missing-value and padding constraints.

The fitting partition determines median/MAD scaling, the co-presence graph, walk supports, class weighting and gradient updates. The stopping partition is used only to choose a checkpoint by average precision over valid positions. Neither dataset-specific labels nor an unseen test split are constructed or accessed by the package.

## Minimal example

```python
from walking_the_line.training import TrainingConfig, fit_binary_model

# fit_batch and stop_batch are externally supplied, subject-disjoint SequenceBatch objects.
result = fit_binary_model(fit_batch, stop_batch, seed=7, config=TrainingConfig())
probabilities = result.predict_proba(stop_batch)
# Use stop_batch.valid == 1 to select real positions.
```

For a complete runnable example using **generated observations**, run `python scripts/train_synthetic.py`. The second demonstration notebook includes the same workflow.

`TrainingConfig` defaults to 80 epochs, patience 12, batch size 32, AdamW with learning rate 1e-4 and weight decay 1e-3, gradient clipping at 2.0, dropout 0.1 and an AP-improvement threshold of 1e-4. The positive class receives the fitting-set negative/positive ratio in the binary cross-entropy loss. The number of Transformer heads defaults to the largest divisor of the walk count up to eight; feed-forward width defaults to four times the number of walks. These architectural choices can be overridden without changing graph-sampling code.

A reviewer can supply an alternative static support through `fit_binary_model(..., mask=custom_mask)`. This does **not** validate how the support was built. Construct it using fitting data only, preserve the desired capacity controls and maintain subject-disjoint stopping and evaluation partitions.

## Numerical safeguards

The returned `TrainingResult` holds the best model state, fitting medians/MAD, and the static support. It does not write files or produce benchmark reports. Public synthetic regression fixtures verify the full mask, logits and one AdamW update. Train different variants on the same controlled split and retain independent evaluation data outside this repository.
