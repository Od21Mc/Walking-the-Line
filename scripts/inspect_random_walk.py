"""Display a walk trace and its actual binary encoder support on synthetic data."""
from __future__ import annotations

import numpy as np
from walking_the_line.graph import co_presence_graph, sample_weighted_walks, paths_to_mask, inspect_walk


def main():
    # Repeated observations create an interpretable co-presence graph.
    presence = np.array([[[1, 1, 0, 0, 0], [1, 1, 1, 0, 0], [0, 0, 1, 1, 0], [0, 0, 1, 1, 1]], [[1, 1, 0, 0, 0], [1, 0, 1, 0, 0], [0, 0, 1, 1, 0], [0, 0, 1, 0, 1]]], dtype=np.float32)
    similarity, adjacency = co_presence_graph(presence, threshold=.4)
    paths = sample_weighted_walks(adjacency, seed=7)
    trace = inspect_walk(paths[0], adjacency)
    print('Node similarities:')
    print(np.round(similarity, 3))
    print('Sampled path:', trace.nodes)
    print('Transitions:', [(s.source, s.destination, round(s.transition_probability, 4)) for s in trace.transitions])
    print('Unique support:', sorted(set(trace.nodes)))
    print('Expanded mask row:', paths_to_mask(paths, num_nodes=5)[0].numpy().astype(int).tolist())


if __name__ == '__main__':
    main()
