# Architecture

## Sequence representation

The network receives ordered, padded sequences of measurement values and binary observation indicators. Each measurement contributes four channels: scaled value, observation indicator, change in scaled value and change in the observation indicator. The channels are stored in blocks; for `D` measurements the input layout is:

`[value(0:D), present(0:D), delta_value(0:D), delta_present(0:D)]`.

Scaling uses a feature-wise median and median absolute deviation fitted on the training observations. Missing numerical values are set to zero after scaling and remain distinguishable through the presence channel. Consecutive-step changes are calculated after that normalization.

## Graph and static support matrix

Let \(m_{t,i}\) indicate whether measurement \(i\) is observed. For distinct measurements \(i\) and \(j\), the graph weight is

\[
 s_{ij}=\frac{\sum_t m_{t,i}m_{t,j}}{(\sqrt{\sum_t m_{t,i}}+\epsilon)(\sqrt{\sum_t m_{t,j}}+\epsilon)}.
\]

Weights below the configured threshold are excluded. An isolated node transitions to itself with probability one. Anchored weighted walks generate sequences of nodes, and distinct visited nodes are expanded into the four corresponding input channels. The result is a fixed binary matrix \(A\).

## Encoder

\[
  h_t=\operatorname{Dropout}\!\left(\operatorname{GELU}\!\left((W\odot A)\,\operatorname{LayerNorm}(x_t)+b\right)\right).
\]

`W` is trainable, while `A` is fixed. The layer is implemented with dense weight storage and elementwise masking; sparse connectivity should not be conflated with sparse-kernel acceleration.

The LayerNorm is global over the input vector. It means the masked affine projection has sparse direct connections, but strict functional independence from out-of-support input coordinates does not hold. The path sampling is offline; inference does not resample walks.

## Temporal module

Learned ordinal embeddings are added to the encoder representations. The network uses a pre-norm, two-layer Transformer with a strictly upper-triangular attention mask and an optional padding mask. A final LayerNorm and a binary prediction head produce logits per time step.

The training example uses padding-masked binary cross-entropy, AdamW, gradient clipping and checkpoint selection on a separate stopping partition. It does not define benchmark-specific targets; see [`training.md`](training.md).

The main extension points are the graph edge definition, the transition kernel, treatment of repeated visits and the representation of walk position. None requires replacing the causal Transformer.
