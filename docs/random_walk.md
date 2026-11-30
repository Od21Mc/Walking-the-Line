# Random walks and sparse supports

The graph-guided input projection consists of three independent operations: graph construction, weighted path sampling and conversion of visited nodes into a binary connection mask.

## Co-presence graph

Each node represents a semantic measurement. Let \(m_{t,i}\in\{0,1\}\) indicate whether measurement \(i\) was observed at time \(t\). The edge weight between distinct nodes is the Ochiai coefficient:

\[
s_{ij} = \frac{\sum_t m_{t,i}m_{t,j}}{(\sqrt{\sum_t m_{t,i}}+\varepsilon)(\sqrt{\sum_t m_{t,j}}+\varepsilon)}.
\]

Only edges meeting the configured threshold are retained (default: 0.5). The adjacency lists contain normalized transition probabilities proportional to the retained weights. An isolated node has a deterministic self-transition.

Implementation: [`co_presence.py`](../src/walking_the_line/graph/co_presence.py).

## Weighted random walks

For each node \(i\), the sampler generates \(R\) independent paths starting at \(i\). Each path contains \(L\) node positions, including the anchor. Defaults are \(R=3\) and \(L=5\). Subsequent nodes are sampled according to the outgoing transition probabilities of the current node.

Paths are reproducible for a given seed using NumPy's `RandomState`. When the number of sampled paths exceeds the configured maximum, the implementation selects a subset with the same random generator. Self-transitions and revisits are permitted.

The `WalkTrace` representation contains the sampled nodes and the probability of every sampled transition.

Implementation: [`walks.py`](../src/walking_the_line/graph/walks.py).

## Sparse connection mask

Each path corresponds to one output coordinate of the input projection. Its binary support contains the **distinct** nodes visited along the path. For \(D\) measurements and four channels per measurement, a visited node \(j\) activates input coordinates \(j\), \(D+j\), \(2D+j\), and \(3D+j\).

The resulting mask has shape \((N_{walks},4D)\). The projection operates on the four-channel input with a trainable weight matrix multiplied elementwise by this fixed mask.

The binary mask does not encode visit order, repeated visits, hop distance or edge-transition probabilities. These are properties of the sampled paths and transition traces, not of the masked linear representation.

Implementation: [`masks.py`](../src/walking_the_line/graph/masks.py) and [`encoder.py`](../src/walking_the_line/models/encoder.py).

## Temporal representation

The sparse projection produces one embedding per observation time step. The [causal Transformer](../src/walking_the_line/models/transformer.py) operates across these temporal embeddings, rather than across the individual walk steps. The graph and support matrix are constructed from fitting-set inputs and remain fixed during inference.
