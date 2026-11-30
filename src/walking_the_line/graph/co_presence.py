"""Weighted co-presence graph used to define the encoder's sparse supports.

Each node represents one semantic measurement. Similarities are computed over
observed measurement indicators from the fitting set, not target labels.
"""
from __future__ import annotations

import numpy as np


def co_presence_graph(presence: np.ndarray, threshold: float = 0.50) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Return the Ochiai similarity matrix and first-order transition lists.

    For binary observation indicators ``m``, the edge weight is
    ``sum(m_i*m_j) / sqrt(sum(m_i)*sum(m_j))``. Isolated nodes acquire a
    deterministic self-transition. The arithmetic and neighbour ordering match
    the RW-in sampling convention, including float32 conversion.

    Parameters
    ----------
    presence: np.ndarray
        Array of shape (vehicles, steps, measurements), with zero at padding.
    threshold: float
        Minimum similarity for a retained edge (inclusive).
    """
    if presence.ndim != 3:
        raise ValueError("presence must have shape (vehicles, steps, measurements)")
    if not 0 < threshold <= 1:
        raise ValueError("The Ochiai threshold must be in (0, 1]")
    flat = presence.reshape(-1, presence.shape[-1]).astype(np.float32)
    norms = np.sqrt(flat.sum(axis=0)) + 1e-8
    similarity = np.asarray((flat.T @ flat) / (norms[:, None] * norms[None, :]), dtype=np.float32)
    np.fill_diagonal(similarity, 0.0)
    adjacency: list[tuple[np.ndarray, np.ndarray]] = []
    for node in range(similarity.shape[0]):
        neighbours = np.where(similarity[node] >= threshold)[0]
        if len(neighbours) == 0:
            neighbours = np.array([node], dtype=np.int64)
            probabilities = np.array([1.0], dtype=np.float64)
        else:
            probabilities = similarity[node, neighbours].astype(np.float64)
            probabilities /= probabilities.sum()
        adjacency.append((neighbours.astype(np.int64), probabilities))
    return similarity, adjacency
