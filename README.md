# Walking the Line

Graph-guided sparse input encoding with a causal Transformer for industrial sequence prediction.

The model builds a weighted graph from measurement co-presence, samples anchored random walks and converts their visited nodes into fixed sparse input supports. A masked projection maps diagnostic observations into a representation processed by a causal Transformer. The repository also includes history-aware Histogram Gradient Boosting and LightGBM baselines.

## Architecture

Each measurement contributes four input channels: a robustly scaled value, an observation indicator, the change in scaled value and the change in observation status. A graph node corresponds to one measurement. By default, three weighted random walks of length five are sampled per node; each walk defines one row of the input projection mask.

The mask preserves the set of visited nodes, but not their order, repetition counts or individual transition probabilities. The masked projection is followed by GELU, dropout, learned ordinal position embeddings, causal Transformer layers and a binary prediction head. See [Architecture](docs/architecture.md) and [Random walks and sparse supports](docs/random_walk.md) for the underlying definitions.

## Source layout

| Component | Module |
|---|---|
| Co-presence similarity and graph adjacency | [`graph/co_presence.py`](src/walking_the_line/graph/co_presence.py) |
| Weighted random-walk sampling and transition traces | [`graph/walks.py`](src/walking_the_line/graph/walks.py) |
| Binary sparse support construction | [`graph/masks.py`](src/walking_the_line/graph/masks.py) |
| RW-in encoder and masked projection | [`models/encoder.py`](src/walking_the_line/models/encoder.py) |
| Causal Transformer and prediction head | [`models/transformer.py`](src/walking_the_line/models/transformer.py) |
| Dataset-neutral model fitting | [`training.py`](src/walking_the_line/training.py) |
| Sequence input schema and validation | [`data/sequences.py`](src/walking_the_line/data/sequences.py) |
| Historical feature construction | [`baselines/history.py`](src/walking_the_line/baselines/history.py) |
| Histogram Gradient Boosting and LightGBM | [`baselines/trees.py`](src/walking_the_line/baselines/trees.py) |

## Installation

Python 3.10 or later is required.

```bash
python -m pip install -e '.[dev,lightgbm]'
```

LightGBM is optional when using only the RW-in Transformer or the scikit-learn HGB baseline.

## Examples

The repository includes two notebooks using generated data only:

- [`01_graph_walk_mask_demo.ipynb`](notebooks/01_graph_walk_mask_demo.ipynb): co-presence graph, sampled paths, transition traces and sparse masks.
- [`02_model_and_baselines.ipynb`](notebooks/02_model_and_baselines.ipynb): model inference, synthetic binary fitting and history-aware tree features.

Equivalent command-line demonstrations are available in [`scripts/`](scripts/). Automated tests run with:

```bash
python -m pytest -q
```

## Data and documentation

No raw or preprocessed benchmark datasets, trained checkpoints, model predictions or experimental performance results are included. Dataset conversion and target construction are external to this package. The input interface accepts preprocessed sequence batches; the same generic interface can accommodate externally prepared industrial data.

Technical documentation is provided for the [input contract](docs/data_contract.md), [training API](docs/training.md), [tree baselines](docs/baselines.md), [model architecture](docs/architecture.md) and [random-walk encoding](docs/random_walk.md).

## License

Distributed under the [MIT License](LICENSE).
