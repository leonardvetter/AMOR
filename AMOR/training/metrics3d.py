"""FlowBench 3D LDC metrics (test metrics after undoing z-score) and model memory."""

from __future__ import annotations

import numpy as np
import torch


def denorm(y_norm: torch.Tensor, y_mean: torch.Tensor, y_std: torch.Tensor) -> torch.Tensor:
    return y_norm * y_std + y_mean


@torch.no_grad()
def eval_split(model, loader, device, y_mean, y_std, relative_field_errors):
    y_mean = y_mean.to(device)
    y_std = y_std.to(device)
    rel_l1s, rel_l2s = [], []
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        pred = model(xb)
        pred_p = denorm(pred, y_mean, y_std)
        true_p = denorm(yb, y_mean, y_std)
        l1, l2 = relative_field_errors(pred_p, true_p)
        rel_l1s.append(l1)
        rel_l2s.append(l2)
    return float(np.mean(rel_l1s)), float(np.mean(rel_l2s))


def model_memory_bytes(n_params: int, bytes_per_param: int = 4) -> int:
    """Trainable weight storage (fp32 default); excludes PCA buffers and optimizer state."""
    return int(n_params) * int(bytes_per_param)


def model_memory_mb(n_params: int, bytes_per_param: int = 4) -> float:
    return model_memory_bytes(n_params, bytes_per_param) / (1024**2)
