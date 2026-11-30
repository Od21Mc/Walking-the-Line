# Suggested source review path

This repository isolates the graph-guided encoder so that a reviewer can modify its design without touching the dataset interfaces or the Transformer.

1. Run `python scripts/inspect_random_walk.py`. Inspect the returned node sequence, transition probabilities, unique support and expanded mask.
2. Read `graph/co_presence.py`. Assess whether co-observation is the intended notion of relatedness.
3. Read `graph/walks.py`. Inspect transition probability normalization, handling of isolated nodes, repeated visits and the use of the random seed.
4. Read `graph/masks.py`. The deliberate information loss from full path to unordered node set occurs here.
5. Read `models/encoder.py`. The only trainable graph-conditioned operator is the masked affine layer; it does not preserve path direction, transition identity or visitation frequency.
6. Read `models/transformer.py`. Temporal self-attention is causal and independent from the graph-construction mechanism.
7. Read `training.py` and run `python scripts/train_synthetic.py`. Fit and stopping partitions are separate; graph construction and robust scaling use fitting observations only.
8. Run `python -m pytest -q` after any modification. The suite locks complete synthetic mask bytes, initialized logits and a single optimizer update, and checks masking, causality and malformed input. Intentional changes to walk sampling may require new synthetic reference fixtures with a documented explanation.

Useful research questions include whether walk order and weighted transitions should survive the mask construction, whether co-presence captures useful measurement relationships, and whether the static support should react to observation history. Use the current implementation as a reference point; experimental alternatives should live on separate branches.

Only synthetic inputs are included; no saved experimental evaluation data are bundled.
