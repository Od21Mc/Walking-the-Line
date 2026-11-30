"""Run the RW-in model and a historical tree baseline on generated sequences."""
from __future__ import annotations

import numpy as np
import torch
from walking_the_line.graph import build_rw_in_mask
from walking_the_line.data import robust_stats, four_channel_input
from walking_the_line.models import CausalBackbone, BinaryBackboneModel
from walking_the_line.baselines import causal_state, always_present_columns, tabular_history_features, make_tree


def main():
    rng = np.random.RandomState(11)
    n, steps, features = 30, 6, 9
    presence = (rng.rand(n, steps, features) > .35).astype(np.float32)
    values = rng.normal(size=(n, steps, features)).astype(np.float32)
    values[presence == 0] = np.nan
    valid = np.ones((n, steps), dtype=np.float32)
    labels = ((rng.rand(n, steps) > .5)).astype(int)
    median, mad = robust_stats(values, presence)
    x = four_channel_input(values, presence, median, mad)
    mask = build_rw_in_mask(presence, seed=7)
    hidden = int(mask.shape[0])
    model = BinaryBackboneModel(CausalBackbone(mask, max_len=steps, n_heads=3, d_ff=max(48, 2*hidden), dropout=.1))
    positions = torch.arange(1, steps + 1).expand(n, -1)
    model.eval()
    with torch.no_grad():
        predictions = model(torch.from_numpy(x), positions)
    packed = {'vals': values, 'pres': presence, 'valid': valid, 'win': positions.numpy(), 'age': positions.numpy()}
    state = causal_state(packed, median, mad)
    tabular = tabular_history_features(packed, state, 'window', always_present_columns(packed))
    tree = make_tree('HGB', dict(learning_rate=.1, max_leaf_nodes=8, min_samples_leaf=4, max_iter=20, max_features=1.0), 7, labels.ravel())
    tree.fit(tabular, labels.ravel())
    print('RW-in output shape:', tuple(predictions.shape))
    print('History baseline input shape:', tabular.shape)
    print('HGB output shape:', tree.predict_proba(tabular[:5]).shape)


if __name__ == '__main__':
    main()
