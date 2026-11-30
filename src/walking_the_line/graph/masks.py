"""Convert full random-walk traces into the fixed RW-in connection mask."""
from __future__ import annotations

import numpy as np
import torch

from .co_presence import co_presence_graph
from .walks import sample_weighted_walks


def paths_to_mask(paths: list[list[int]], num_nodes: int, channels: int = 4) -> torch.Tensor:
    """Return ``[number_of_walks, channels * num_nodes]`` binary support mask.

    Repeated visits are collapsed; the order of visits is *not* represented by
    the masked linear layer. Channels are stored as contiguous blocks across
    nodes, not interleaved per node. This distinction is worth preserving in
    any follow-up architecture that uses walk order explicitly.
    """
    if channels < 1 or num_nodes < 1:
        raise ValueError("channels and num_nodes must be positive")
    mask = np.zeros((len(paths), channels * num_nodes), dtype=np.float32)
    for row, path in enumerate(paths):
        nodes = np.unique(np.asarray(path, dtype=np.int64))
        if np.any(nodes < 0) or np.any(nodes >= num_nodes):
            raise ValueError("A walk visits an out-of-range node")
        for channel in range(channels):
            mask[row, nodes + channel * num_nodes] = 1.0
    return torch.tensor(mask, dtype=torch.float32)


def build_rw_in_mask(presence: np.ndarray, seed: int, threshold: float = 0.50, walks_per_node: int = 3, walk_length: int = 5, max_walks: int = 2046) -> torch.Tensor:
    """Build the static RW-in mask from fitting-set observation indicators."""
    _, adjacency = co_presence_graph(presence, threshold=threshold)
    paths = sample_weighted_walks(adjacency, seed, walks_per_node, walk_length, max_walks)
    return paths_to_mask(paths, presence.shape[-1], channels=4)
