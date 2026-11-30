# Dataset-neutral input contract

No benchmark records, conversion notebooks or downloaded datasets are included. Data owners supply sequences which have already been converted, ordered and assigned their chosen targets.

`SequenceBatch` has the following fields:

| Field | Shape | Meaning |
|---|---|---|
| `values` | `(N,T,D)` | Raw numeric measurements; NaN when absent at valid slots |
| `presence` | `(N,T,D)` | 1 when a measurement was observed |
| `labels` | `(N,T)` | User-defined training target for valid slots |
| `valid` | `(N,T)` | 1 for a real sequence step, 0 for padding |
| `positions` | `(N,T)` | One-based ordinal position |
| `age` (optional) | `(N,T)` | Absolute age or cycle index for historical baselines |

You can load an externally prepared `.npz` containing these arrays with `load_prepared_npz(path)`. The loader checks dimensions and uses `allow_pickle=False`. Original entity IDs are not required for a forward pass. The data owner must prevent subject overlap when creating training and stopping/evaluation partitions.

For Bosch, SCANIA and C-MAPSS, conversion of public source data into this shape and all label semantics are application-specific and are not performed by the package. When using an age-based baseline, provide `age` explicitly rather than inferring it from the window position.

The model's graph, robust normalization and tree historical statistics must be fitted exclusively on the fitting partition. The causal Transformer must be evaluated with correct padding and ordinal-position arrays.

Local dataset files should be stored outside the repository or under ignored local directories.

## Validation rules

`SequenceBatch.validate()` requires a binary `presence` tensor and binary `valid` mask. Valid slots must form a contiguous prefix of each sequence, and each sequence must contain at least one valid slot. Padded slots have zero presence and their numerical values must be NaN or zero. At valid slots, missing measurements must be NaN (zero is a valid measurement value when present). Observed values must be finite, labels at valid slots must be binary, and positions at valid slots must be positive integers. An optional `age` must be finite at valid slots. Labels must be finite throughout; those at padded slots are ignored by the training loss.

This contract is deliberately strict about missing values: arbitrary numerical placeholders for absent measurements are not accepted. Convert those placeholders to NaN or zero before loading the batch. `four_channel_input()` preserves the four-channel scaling and consecutive-slot difference semantics; it does not add an imputation model.

## Fitting boundary

Provide fit and stopping partitions with identical measurement columns and padded sequence length. The training API fits graph structure and robust scaling on the fitting partition only, then uses the stopping partition solely for checkpoint selection. Since entity identifiers are not part of the input contract, the package cannot determine whether the two partitions overlap; this is the data owner's responsibility.
