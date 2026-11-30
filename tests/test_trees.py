import numpy as np
import pytest
from walking_the_line.baselines.trees import make_tree, sample_search_space, ensemble_predict


def binary_data():
    rng = np.random.RandomState(17)
    x = rng.randn(80, 7).astype('float32')
    y = (x[:, 0] > 0).astype(int)
    return x, y


def test_deterministic_search_space():
    from walking_the_line.baselines.trees import HGB_SPACE
    assert sample_search_space(HGB_SPACE, 5, 2027) == sample_search_space(HGB_SPACE, 5, 2027)


def test_hgb_smoke():
    x, y = binary_data()
    params = dict(learning_rate=.1, max_leaf_nodes=15, min_samples_leaf=5, l2_regularization=0.0, max_iter=10, max_features=1.0)
    p = ensemble_predict('HGB', params, x, y, x[:3], seeds=(7,))
    assert p.shape == (3,)
    assert np.all((p >= 0) & (p <= 1))


def test_lightgbm_smoke():
    pytest.importorskip('lightgbm')
    x, y = binary_data()
    params = dict(n_estimators=10, learning_rate=.1, num_leaves=7, min_child_samples=5, colsample_bytree=1.0, subsample=1.0, reg_lambda=1.0, pos_scale='none')
    model = make_tree('LGBM', params, seed=7, training_labels=y).fit(x, y)
    assert model.predict_proba(x[:4]).shape == (4, 2)


def test_degenerate_search_space_terminates():
    assert sample_search_space({'a': [1]}, 5) == [{'a': 1}]
    assert len(sample_search_space({'a': [1, 2], 'b': [0]}, 99)) == 2


def test_invalid_trial_requests_are_rejected():
    with pytest.raises(ValueError):
        sample_search_space({'a': [1]}, 0)
    with pytest.raises(ValueError):
        sample_search_space({'a': []}, 1)
