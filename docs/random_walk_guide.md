# Random walk and support construction

The graph-guided component is deliberately split into three small modules so that each modeling decision can be inspected without reading the training code.

### 1. Construct the graph

`graph/co_presence.py::co_presence_graph` computes pairwise Ochiai co-occurrence scores on the supplied fitting-set observation indicators. A threshold defines the graph; neighbour transition probabilities are proportional to retained weights. Nodes without neighbours have a self-transition.

### 2. Sample anchored walks

`graph/walks.py::sample_weighted_walks` starts `R` independent walks at each semantic node, uses `L` positions per walk and samples with a seeded NumPy `RandomState`. This preserves repeatable paths. `inspect_walk` reconstructs each visited edge and its transition probability for inspection.

### 3. Collapse visits into supports

`graph/masks.py::paths_to_mask` takes unique visited nodes. Repeated visits are discarded and order is not retained in the final binary mask. A node activates four channel positions at offsets `0`, `D`, `2D` and `3D`. This is an architectural choice rather than a property required by random walks.

### 4. Apply the support

`models/encoder.py::MaskedLinear` multiplies a trainable matrix by the binary support mask on every forward pass. The transformer receives one embedding per temporal position, not one token per walk step.

## Review and modification

Run `python scripts/inspect_random_walk.py` to inspect a complete trace on a small synthetic graph. A change to the transition kernel belongs in `walks.py`; a change to graph similarity belongs in `co_presence.py`; a change to the use of path order or repeated visits belongs in `masks.py` and the encoder interface.

Keep `tests/test_graph.py` as a reference for the existing implementation. A new sampler should be assessed against a controlled random support construction with matched cardinality and a fixed data split. Use a separate branch and retain the fixed synthetic regression fixtures to distinguish intended changes from accidental ones.

The graph reflects co-execution, not causal physical influence or predictive complementarity. A different graph has to be justified and tested; the existence of nonrandom graph structure is not evidence that it improves downstream predictions.
