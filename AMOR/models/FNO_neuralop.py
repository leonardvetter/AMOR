"""FNO baselines from neuraloperator (`neuralop.models.FNO`, version 2.0.0).

``FNO2d`` and ``FNO3d`` construct ``FNO(n_modes, in_channels, out_channels,
hidden_channels, n_layers)`` with the library defaults: grid positional
embedding, lifting/projection channel ratio 2, channel MLP with soft-gating
skip, linear FNO skip, no normalization, GELU. ``n_modes=(m, ...)`` keeps m
modes along each non-last axis (wave numbers -m/2 .. m/2-1) and m//2+1 along
the last (real-FFT) axis.
"""

from __future__ import annotations

import torch.nn as nn
from neuralop.models import FNO


class _NeuralopFNO(nn.Module):
    ndim = 0

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        width: int = 24,
        modes=None,
        n_layers: int = 4,
    ):
        super().__init__()
        modes = tuple(int(m) for m in (modes if modes is not None else (12,) * self.ndim))
        if len(modes) != self.ndim:
            raise ValueError(f"{type(self).__name__} expects {self.ndim} modes, got {modes}")
        self.model = FNO(
            n_modes=modes,
            in_channels=int(in_channels),
            out_channels=int(out_channels),
            hidden_channels=int(width),
            n_layers=int(n_layers),
        )

    def forward(self, x):
        return self.model(x)

    # neuralop's BaseModel adds a non-tensor "_metadata" entry (constructor
    # arguments) to its state dict; it is not a parameter or buffer and is
    # dropped so that strict loading and tensor-only checkpoint code work.
    def state_dict(self, *args, **kwargs):
        sd = super().state_dict(*args, **kwargs)
        for key in [k for k in sd if k.endswith("_metadata")]:
            sd.pop(key)
        return sd

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        state_dict = {k: v for k, v in state_dict.items() if not k.endswith("_metadata")}
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class FNO2d(_NeuralopFNO):
    """2D FNO, input (B, C_in, H, W)."""

    ndim = 2


class FNO3d(_NeuralopFNO):
    """3D FNO, input (B, C_in, D, H, W)."""

    ndim = 3
