"""Real Fourier basis on a uniform periodic grid with the rectangular mode set of FNO.

Retained wave numbers: one entry of ``modes`` per axis. An integer a on an axis other than the
last retains k_d in [-a, a); an integer b on the last axis retains k in [0, b); a pair (lo, hi)
retains k_d in [lo, hi) on any axis.
FNO conventions: Li et al. (2021), SpectralConv2d(modes1, modes2): modes = (modes1, modes2);
neuraloperator FNO, n_modes = (m_1, ..., m_d): modes = (m_1 // 2, ..., m_d // 2 + 1);
AMOR repository FNO_model.SpectralConv2d at commit dff92eb, modes (m_x, m_y): modes = ((0, m_x), (0, m_y)).

The retained exponentials exp(i theta_k), theta_k(x) = 2 pi sum_d k_d x_d / n_d (x_d the integer
grid index), are grouped into conjugate classes {k, -k mod n}. A class with k = -k mod n gives one
real row cos(theta_k) / sqrt(N); any other class gives the pair cos(theta_k) / sqrt(N/2),
sin(theta_k) / sqrt(N/2), N = prod(n_d). The rows are orthonormal in the Euclidean inner product
of the grid. For a pair, the coefficients (a, b) of a field relate to its DFT coefficient by
hat u(k) = sqrt(N/2) (a - i b); multiplication of hat u(k) by a complex matrix is the real map
(a, b) -> (A a + B b, A b - B a), which the 'complex' mode coupling of ReducedBasisBlock spans.
"""
from __future__ import annotations

import itertools
from typing import Sequence

import numpy as np


def fourier_mode_set(shape: Sequence[int], modes: Sequence[int]) -> list[tuple[int, ...]]:
    """Retained wave numbers in rectangular FNO form (see module docstring)."""
    shape = tuple(int(s) for s in shape)
    if len(shape) != len(modes) or len(shape) < 1:
        raise ValueError(f"modes {modes} must have one entry per axis of shape {shape}")
    ranges = []
    for d, m in enumerate(modes):
        if isinstance(m, (tuple, list)):
            ranges.append(range(int(m[0]), int(m[1])))
        elif d < len(shape) - 1:
            ranges.append(range(-int(m), int(m)))
        else:
            ranges.append(range(0, int(m)))
    for d, r in enumerate(ranges):
        if len(set(k % shape[d] for k in r)) != len(r):
            raise ValueError(f"modes {modes} alias on axis {d} of a grid of size {shape[d]}")
    return list(itertools.product(*ranges))


def fourier_rows(shape: Sequence[int], modes: Sequence[int]):
    """Orthonormal real Fourier rows of the retained classes.

    Returns rows (K, N) float32, pairs (P, 2) int64 (row indices of the cos and sin row of each
    pair), real (R,) int64 (row indices of self-conjugate classes), and wave (K, d) int64 (the
    representative wave number of each row). Rows are ordered by |k|^2, then by representative.
    """
    shape = tuple(int(s) for s in shape)
    n_total = int(np.prod(shape))
    classes = {}
    for k in fourier_mode_set(shape, modes):
        km = tuple(k[d] % shape[d] for d in range(len(shape)))
        kc = tuple((-k[d]) % shape[d] for d in range(len(shape)))
        key = min(km, kc)
        if key not in classes:
            classes[key] = (k, km == kc)

    def signed(km):
        return tuple(v - shape[d] if v > shape[d] // 2 else v for d, v in enumerate(km))

    order = sorted(classes, key=lambda key: (sum(v * v for v in signed(key)), signed(key)))
    grids = np.meshgrid(*[np.arange(s, dtype=np.float64) for s in shape], indexing="ij")
    rows, wave, pairs, real = [], [], [], []
    for key in order:
        k, self_conj = classes[key]
        theta = sum(2.0 * np.pi * k[d] * grids[d] / shape[d] for d in range(len(shape))).reshape(-1)
        if self_conj:
            real.append(len(rows))
            rows.append(np.cos(theta) / np.sqrt(n_total))
            wave.append(k)
        else:
            pairs.append((len(rows), len(rows) + 1))
            rows.append(np.cos(theta) / np.sqrt(n_total / 2.0))
            rows.append(np.sin(theta) / np.sqrt(n_total / 2.0))
            wave.extend([k, k])
    return (np.asarray(rows, dtype=np.float32), np.asarray(pairs, dtype=np.int64).reshape(-1, 2),
            np.asarray(real, dtype=np.int64), np.asarray(wave, dtype=np.int64))
