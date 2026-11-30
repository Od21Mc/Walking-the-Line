import numpy as np
import pytest

from walking_the_line.data import SequenceBatch


def valid_batch():
    values = np.array([[[1., np.nan], [2., 3.], [np.nan, np.nan]]], dtype=np.float32)
    presence = np.array([[[1., 0.], [1., 1.], [0., 0.]]], dtype=np.float32)
    valid = np.array([[1., 1., 0.]], dtype=np.float32)
    labels = np.array([[1., 0., 0.]], dtype=np.float32)
    positions = np.array([[1, 2, 3]], dtype=np.int64)
    return SequenceBatch(values, presence, labels, valid, positions)


def test_valid_batch_with_padding():
    valid_batch().validate()


@pytest.mark.parametrize("change", [
    lambda b: b.presence.__setitem__((0, 2, 0), 1.),
    lambda b: b.presence.__setitem__((0, 1, 1), 0.5),
    lambda b: b.values.__setitem__((0, 1, 1), np.inf),
    lambda b: b.values.__setitem__((0, 0, 1), 25.),
    lambda b: b.valid.__setitem__((0, 0), 0.),
    lambda b: b.labels.__setitem__((0, 0), 0.5),
    lambda b: b.positions.__setitem__((0, 0), 0),
])
def test_rejects_inconsistent_arrays(change):
    batch = valid_batch()
    change(batch)
    with pytest.raises(ValueError):
        batch.validate()


def test_valid_missing_zero_sentinel_is_rejected():
    batch = valid_batch()
    batch.values[0, 0, 1] = 0.
    with pytest.raises(ValueError):
        batch.validate()


def test_padded_zero_sentinel_is_accepted():
    batch = valid_batch()
    batch.values[0, 2] = 0.
    batch.validate()
