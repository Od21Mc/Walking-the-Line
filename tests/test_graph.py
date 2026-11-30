import numpy as np
import torch

from walking_the_line.graph import co_presence_graph, sample_weighted_walks, inspect_walk, paths_to_mask, build_rw_in_mask


def toy_presence():
    rng = np.random.RandomState(404)
    presence = (rng.random_sample((8, 7, 17)) < 0.6).astype(np.float32)
    presence[:, :, 2] = 0  # isolated measurement
    return presence


def test_mask_is_deterministic_and_has_expected_channel_blocks():
    presence = toy_presence()
    mask = build_rw_in_mask(presence, seed=7)
    assert mask.shape == (51, 68)
    assert torch.equal(mask, build_rw_in_mask(presence, seed=7))
    # Checked against the unmodified RW-in reference on this synthetic fixture.
    assert int(mask.sum()) == 884
    assert mask.dtype == torch.float32


def test_walk_trace_preserves_order_and_mask_collapses_revisits():
    _, adj = co_presence_graph(toy_presence())
    paths = sample_weighted_walks(adj, seed=42)
    trace = inspect_walk(paths[0], adj)
    assert trace.nodes == tuple(paths[0])
    assert len(trace.transitions) == len(paths[0]) - 1
    mask = paths_to_mask(paths, num_nodes=17)
    assert np.all(mask[0, :17].numpy() == mask[0, 17:34].numpy())
    assert np.all(mask[0, :17].numpy() == mask[0, 34:51].numpy())
    assert np.all(mask[0, :17].numpy() == mask[0, 51:68].numpy())
    assert all(0 < step.transition_probability <= 1 for step in trace.transitions)


def test_isolated_node_uses_self_transition():
    _, adj = co_presence_graph(toy_presence())
    assert adj[2][0].tolist() == [2]
    assert adj[2][1].tolist() == [1.0]
    paths = sample_weighted_walks(adj, seed=13)
    assert paths[2 * 3] == [2] * 5


def test_all_isolated_nodes_and_walk_cap():
    presence = np.zeros((3, 4, 7), dtype=np.float32)
    similarity, adjacency = co_presence_graph(presence)
    np.testing.assert_array_equal(similarity, np.zeros((7, 7), np.float32))
    walks = sample_weighted_walks(adjacency, seed=7, walks_per_node=3, walk_length=5, max_walks=12)
    assert len(walks) == 12
    assert all(len(set(path)) == 1 for path in walks)
    mask = paths_to_mask(walks, num_nodes=7)
    assert mask.shape == (12, 28)
    assert torch.all(mask.sum(dim=1) == 4)


def test_invalid_threshold_rejected():
    import pytest
    with pytest.raises(ValueError, match="threshold"):
        co_presence_graph(toy_presence(), threshold=0)
