"""Train/validation/test splits and seeding.

Default protocol: sequential split (first 70% train, next 20% validation,
remainder test). Split, normalization statistics, batch order (``DATA_SEED``)
and frozen-basis RNGs do not depend on the run seed; the run seed sets the
weight initialization only. Kolmogorov uses ``seeded_split`` with the fixed
seed 42 (pair-level permutation, independent of the run seed) instead.
"""
from __future__ import annotations

import numpy as np
import torch

TRAIN_FRAC = 0.7
VAL_FRAC = 0.2
DATA_SEED = 0
SPLIT_RULE = (
    "sequential first-N, 0.7/0.2/remainder; split, normalization, batch order "
    f"(seed {DATA_SEED}) and frozen-basis RNG do not depend on the run seed; "
    "run seed sets weight initialization only"
)
KOLMOGOROV_SPLIT_RULE = (
    "pair-level permutation with fixed seed 42, fractions 0.7/0.2/remainder; "
    f"normalization, batch order (seed {DATA_SEED}) and frozen-basis RNG do not depend "
    "on the run seed; run seed sets weight initialization only"
)


def _split_sizes(n: int, train_frac: float, val_frac: float) -> tuple[int, int]:
    n_train = int(train_frac * n)
    n_val = int(val_frac * n)
    if n_train < 1 or n_train + n_val >= n:
        raise ValueError(f"split of n={n} leaves an empty part (train={n_train}, val={n_val})")
    return n_train, n_val


def sequential_split(
    n: int,
    train_frac: float = TRAIN_FRAC,
    val_frac: float = VAL_FRAC,
):
    """Return train, validation, and test index arrays (contiguous blocks)."""
    n = int(n)
    n_train, n_val = _split_sizes(n, train_frac, val_frac)
    idx = np.arange(n)
    return idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]


def seeded_split(
    n: int,
    seed: int,
    train_frac: float = TRAIN_FRAC,
    val_frac: float = VAL_FRAC,
):
    """Return train, validation, and test index arrays of a seeded permutation."""
    n = int(n)
    n_train, n_val = _split_sizes(n, train_frac, val_frac)
    perm = np.random.default_rng(int(seed)).permutation(n)
    return perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]


def shuffle_generator(seed: int = DATA_SEED) -> torch.Generator:
    """Generator for DataLoader shuffling; ``DATA_SEED`` unless a seed is given."""
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


def apply_weight_seed(seed: int) -> None:
    """Seed torch and NumPy from the run seed. Does not change architecture."""
    seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
