# Walking the Line

Graph-guided sparse input encoding for causal industrial sequence prediction.

The implementation uses co-presence relationships between measurements to build a weighted graph. Anchored random walks define sparse supports for an input projection, and a causal Transformer models the temporal sequence of those representations. Historical histogram-gradient-boosted and LightGBM baselines are provided as separate modules.

The repository is organized for code inspection and experimentation with the random-walk component. **No benchmark datasets, preprocessed records, checkpoints, benchmark predictions or numerical evaluation results are distributed. Synthetic numerical fixtures are included for code regression tests.** The examples and tests use generated data only.

## Find the relevant code

| Area | Entry point |
|---|---|
| Co-presence graph and Ochiai weights | [`graph/co_presence.py`](src/walking_the_line/graph/co_presence.py) |
| Weighted walk sampling and transition trace | [`graph/walks.py`](src/walking_the_line/graph/walks.py) |
| Walk-to-support projection | [`graph/masks.py`](src/walking_the_line/graph/masks.py) |
| Masked RW-in encoder | [`models/encoder.py`](src/walking_the_line/models/encoder.py) |
| Causal Transformer and prediction head | [`models/transformer.py`](src/walking_the_line/models/transformer.py) |
| Dataset-neutral binary training | [`training.py`](src/walking_the_line/training.py) |
| Causal history features for trees | [`baselines/history.py`](src/walking_the_line/baselines/history.py) |
| HGB and LightGBM | [`baselines/trees.py`](src/walking_the_line/baselines/trees.py) |

For a suggested review sequence, start at [`docs/supervisor_review.md`](docs/supervisor_review.md).

## Install

Requires Python 3.10 or newer.

```bash
python -m pip install -e '.[dev,lightgbm]'
python scripts/inspect_random_walk.py
python scripts/synthetic_pipeline_demo.py
python scripts/train_synthetic.py
python scripts/check_notebooks.py
python -m pytest -q
```

The optional LightGBM dependency is required only to run its baseline. The random-walk model and the HGB baseline are independent of LightGBM.

## Examples

The two notebooks are written for this source layout and start from synthetic inputs:

- [`01_graph_walk_mask_demo.ipynb`](notebooks/01_graph_walk_mask_demo.ipynb) follows weighted transitions through to the final sparse mask.
- [`02_model_and_baselines.ipynb`](notebooks/02_model_and_baselines.ipynb) runs the RW-in Transformer, trains a binary predictor on separate synthetic partitions and constructs historical tree inputs.

Both notebooks are distributed without saved outputs or previous execution traces. `scripts/check_notebooks.py` runs their pure-Python cells against synthetic data.

## Model outline

A measurement corresponds to one graph node. For an input with `D` measurements and four channels per measurement, three length-five walks are sampled per node by default. Every walk produces one binary support row over `4D` input coordinates. The original order of visits can be inspected using `inspect_walk`; the encoder itself collapses repeated visits to distinct nodes and does **not** use path order.

The masked projection is followed by GELU, dropout and a two-layer causal Transformer with learned ordinal positions. A binary head produces a score for each valid sequence position. The architecture and its limits are detailed in [`docs/architecture.md`](docs/architecture.md).

## Data interfaces

The public benchmark workflows supported by the code are Bosch, SCANIA and C-MAPSS. Dataset conversion and target construction are intentionally external: pass preprocessed, aligned sequences to the model and the baselines through the documented [`SequenceBatch`](src/walking_the_line/data/sequences.py) contract. No data is downloaded automatically. See [`docs/data_contract.md`](docs/data_contract.md) for the strict missing-data and padding conventions. For a minimal training example see [`docs/training.md`](docs/training.md).

Historical HGB and LightGBM implementations use fitting-only robust statistics, previous observations, running summaries, elapsed steps and the selected age/window representation. See [`docs/baselines.md`](docs/baselines.md) and [`configs/tree_baselines.json`](configs/tree_baselines.json).

## Testing and modification

`tests/` contains deterministic full-mask checksums, numerical forward and one-step optimization fixtures, malformed-input checks, causal-attention and causal-history tests. These checks are deliberately independent of access to benchmark files. If you change walk selection, keep the before/after masks and run the checks described in [`docs/random_walk_guide.md`](docs/random_walk_guide.md).

## License

MIT. See [`LICENSE`](LICENSE).
