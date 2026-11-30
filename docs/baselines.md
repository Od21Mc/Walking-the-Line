# Historical tree baselines

The repository includes a history-aware tabular representation and two tree estimators: `HistGradientBoostingClassifier` and `LGBMClassifier`.

## Input features

For each observed or padded sequence slot, `causal_state()` updates its statistics using current and preceding observations only. `tabular_history_features()` extracts rows corresponding to valid slots, with:

- observed scaled value and explicit presence;
- difference from the preceding observed value;
- carried-forward last value, running mean, minimum and maximum;
- measurement count and steps since the most recent observation;
- actual age or ordinal window position.

Counts and elapsed-step columns are omitted for nearly always-present measurements (observation rate over 0.99 on the fitting partition). Missing numerical information is kept as NaN in the tree input.

The numerical scaling is robust asinh, using fitting-set median and MAD. The tree feature set is intentionally independent from the four-channel RW-in neural representation.

## Estimators and model selection

`baselines/trees.py` contains deterministic parameter sampling and model construction. HGB uses explicit `early_stopping=False` during each candidate fit. LightGBM supports the same historical search, with a configurable class scale factor. Candidate models are trained on fitting observations and selected on a disjoint stopping subset. The search and the final fitted ensemble use seed values set by the caller.

`configs/tree_baselines.json` contains the dataset-specific model settings and age/window policies for the supported public benchmarks. These are hyperparameters, not stored evaluation reports.

For user-supplied, disjoint preprocessed batches, `scripts/run_baselines.py` demonstrates how to prepare features and select an estimator. No benchmark files are shipped and no numerical evaluation table is created by that script.
