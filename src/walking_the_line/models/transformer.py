"""Two-layer causal Transformer used downstream of the RW-in encoder."""
from __future__ import annotations

import torch
from torch import nn
from .encoder import RWInEncoder


class CausalBackbone(nn.Module):
    """RW encoder followed by learned ordinal positions and causal attention.

    Each valid time step becomes one Transformer token, independent of how
    many distinct nodes a walk visits. The two pre-norm layers use a strictly
    upper-triangular attention mask; later tokens cannot affect earlier ones.
    """

    def __init__(self, mask: torch.Tensor, max_len: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.d_model = int(mask.shape[0])
        self.max_len = int(max_len)
        if self.d_model % n_heads != 0:
            raise AssertionError((self.d_model, n_heads))
        self.enc = RWInEncoder(mask, dropout)
        self.pos_emb = nn.Embedding(self.max_len, self.d_model)
        layer = nn.TransformerEncoderLayer(d_model=self.d_model, nhead=int(n_heads), dim_feedforward=int(d_ff), dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(layer, num_layers=2)
        self.final_norm = nn.LayerNorm(self.d_model)

    @staticmethod
    def causal_mask(length: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1)

    def forward_stages(self, x: torch.Tensor, positions: torch.Tensor, pad_mask: torch.Tensor | None = None):
        """Return intermediate layers and final normalized representations.

        Parameters
        ----------
        x : tensor, shape (batch, steps, 4 * measurements)
        positions : tensor, shape (batch, steps)
            One-based ordinal positions; values beyond ``max_len`` are clamped.
        pad_mask : bool tensor, shape (batch, steps), optional
            True marks padding, which is excluded as an attention key.

        Returns
        -------
        stages : list of tensors, each (batch, steps, walks)
        last : tensor, shape (batch, steps, walks)
        normalized : tensor, shape (batch, steps, walks)
        """
        _, length, _ = x.shape
        hidden = self.enc(x)
        position_indices = positions.long().clamp(min=1, max=self.max_len) - 1
        hidden = hidden + self.pos_emb(position_indices)
        attention_mask = self.causal_mask(length, x.device)
        stages = []
        for layer in self.tr.layers:
            hidden = layer(hidden, src_mask=attention_mask, src_key_padding_mask=pad_mask)
            stages.append(hidden)
        return stages, hidden, self.final_norm(hidden)


class BinaryBackboneModel(nn.Module):
    """Per-time-step binary head over normalized Transformer embeddings.

    Forward returns logits of shape ``(batch, steps)``; callers must mask
    padded entries when computing losses or metrics.
    """

    def __init__(self, backbone: CausalBackbone):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.d_model, 1)

    def forward(self, x: torch.Tensor, positions: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        _, _, normalized = self.backbone.forward_stages(x, positions, pad_mask)
        return self.head(normalized).squeeze(-1)
