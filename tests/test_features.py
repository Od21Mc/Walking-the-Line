import numpy as np

from walking_the_line.data import robust_stats, four_channel_input, SequenceBatch
from walking_the_line.baselines import causal_state, always_present_columns, tabular_history_features


def example_batch():
    rng = np.random.RandomState(34)
    n, t, d = 9, 6, 5
    vals = rng.randn(n, t, d).astype(np.float32)
    pres = (rng.rand(n, t, d) > 0.5).astype(np.float32)
    vals[pres == 0] = np.nan
    valid = np.ones((n, t), dtype=np.float32)
    valid[0, -2:] = 0
    pres[0, -2:] = 0
    vals[0, -2:] = np.nan
    return {"vals": vals, "pres": pres, "valid": valid, "win": np.tile(np.arange(1, t + 1), (n, 1)), "age": np.tile(np.arange(31, 31 + t), (n, 1))}


def test_original_four_channel_layout():
    packed = example_batch()
    median, mad = robust_stats(packed['vals'], packed['pres'])
    features = four_channel_input(packed['vals'], packed['pres'], median, mad)
    d = packed['vals'].shape[-1]
    assert features.shape[-1] == 4 * d
    np.testing.assert_array_equal(features[..., d:2 * d], packed['pres'])
    np.testing.assert_array_equal(features[:, 0, 2 * d:3 * d], 0)


def test_historical_state_is_causal():
    packed = example_batch()
    d = packed['vals'].shape[-1]
    med = np.zeros(d, np.float32)
    mad = np.ones(d, np.float32)
    original = causal_state(packed, med, mad)
    altered = {name: value.copy() for name, value in packed.items()}
    altered['vals'][:, 4:] = 3000
    altered['pres'][:, 4:] = 1
    after = causal_state(altered, med, mad)
    for key in original:
        np.testing.assert_array_equal(original[key][:, :4], after[key][:, :4])


def test_baseline_inputs_are_derived_from_valid_rows_only():
    packed = example_batch()
    d = packed['vals'].shape[-1]
    med = np.zeros(d, np.float32)
    mad = np.ones(d, np.float32)
    state = causal_state(packed, med, mad)
    columns = always_present_columns(packed)
    features = tabular_history_features(packed, state, position_mode='age', always_present=columns)
    assert features.shape[0] == int(packed['valid'].sum())
    np.testing.assert_array_equal(features[:, -1], packed['age'][packed['valid'] > .5])


def test_data_contract_rejects_misaligned_shapes():
    packed = example_batch()
    obj = SequenceBatch(packed['vals'], packed['pres'], np.zeros_like(packed['valid']), packed['valid'], packed['win'])
    obj.validate()
    obj.labels = obj.labels[:, 1:]
    try:
        obj.validate()
    except ValueError:
        return
    raise AssertionError('Misaligned labels were accepted')
