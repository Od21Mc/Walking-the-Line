"""Reproducible first-order weighted random walks, with optional trace output."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class WalkStep:
    source: int
    destination: int
    transition_probability: float


@dataclass(frozen=True)
class WalkTrace:
    nodes: tuple[int, ...]
    transitions: tuple[WalkStep, ...]


def sample_weighted_walks(adjacency: list[tuple[np.ndarray, np.ndarray]], seed: int, walks_per_node: int = 3, walk_length: int = 5, max_walks: int = 2046) -> list[list[int]]:
    """Sample anchored paths in node order with NumPy's legacy RandomState.

    RandomState consumption, including the optional output truncation, is
    deliberate: each seed must reproduce the same sequence of supports.
    Self-transitions can occur for isolated nodes and may create repeated visits.
    """
    if walks_per_node < 1 or walk_length < 1 or max_walks < 1:
        raise ValueError("walks_per_node, walk_length and max_walks must be positive")
    rng = np.random.RandomState(seed)
    walks: list[list[int]] = []
    for anchor in range(len(adjacency)):
        for _ in range(walks_per_node):
            current = anchor
            path = [current]
            for _ in range(walk_length - 1):
                neighbours, probabilities = adjacency[current]
                current = int(rng.choice(neighbours, p=probabilities))
                path.append(current)
            walks.append(path)
    if len(walks) > max_walks:
        keep = rng.choice(len(walks), size=max_walks, replace=False)
        walks = [walks[j] for j in sorted(keep)]
    return walks


def inspect_walk(path: list[int], adjacency: list[tuple[np.ndarray, np.ndarray]]) -> WalkTrace:
    """Recover per-transition probabilities without changing sampled paths."""
    steps = []
    for source, destination in zip(path[:-1], path[1:]):
        neighbours, probabilities = adjacency[source]
        matches = np.where(neighbours == destination)[0]
        if not len(matches):
            raise ValueError(f"Transition {source} -> {destination} is absent from the graph")
        steps.append(WalkStep(int(source), int(destination), float(probabilities[matches[0]])))
    return WalkTrace(tuple(int(n) for n in path), tuple(steps))
