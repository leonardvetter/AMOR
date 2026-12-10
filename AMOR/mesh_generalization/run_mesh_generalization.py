#!/usr/bin/env python3
"""
Zero-shot mesh transfer of a trained nonlinear-diffusion operator.

Default protocol (strategy ``dual_pinv``): one AMOR model trained on the
nonlinear diffusion dataset (length scales (l_m, l_f) = (0.3, 0.2), first
10000 samples of ``nonlinear_fvar_5_flen_0.2_mvar_1_mlen_0.3_big.npz``,
sequential 70/20/10 split, n_s = 7000 training samples, native grid 100x100)
is transferred without retraining to other grids by bilinearly interpolating
the decoder modes, B = P Phi_1, and using the dual encoder, which for equal
weights is E = (B^T B)^{-1} B^T = pinv(B). Every sample of each
``..._res{N}.npz`` file is a test sample. Inputs and targets are z-scored per
channel with the training-split statistics of the native grid. Errors are
per-sample relative L1/L2 of the denormalized fields (sum|pred-true| /
sum|true| over the flattened field, then the mean over samples), in percent.

Optional strategies ``algebraic``, ``l2_sparse``, ``l2_dense``,
``pseudoinverse`` and ``weighted_pseudoinverse`` evaluate the model on the
native grid (bilinearly resampled input) and transfer each predicted field to
the target grid with a P1 finite-element operator.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from AMOR.paths import expand  # noqa: E402

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
from functools import lru_cache  # noqa: E402
from typing import Dict, Tuple  # noqa: E402

import numpy as np  # noqa: E402
import scipy.linalg as la  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from AMOR.data.splits import (  # noqa: E402
    DATA_SEED,
    SPLIT_RULE,
    apply_weight_seed,
    sequential_split,
    shuffle_generator,
)
from AMOR.models.amor import AMOR  # noqa: E402
from AMOR.models.FNO_neuralop import FNO2d  # noqa: E402
from AMOR.models.PCANet import PCANet  # noqa: E402
from AMOR.models.PCAReducer import PCAReducerMultiChannel  # noqa: E402
from AMOR.training.loop2d import train_model  # noqa: E402

DATASET_TAG = "fvar_5_flen_0.2_mvar_1_mlen_0.3"
DEFAULT_DATA_PATH = f"${{AMOR_SCRATCH_DATA}}/nonlinear_{DATASET_TAG}_big.npz"
DEFAULT_RES_TEMPLATE = f"${{AMOR_SCRATCH_DATA}}/nonlinear_{DATASET_TAG}_res{{res}}.npz"
DEFAULT_CHECKPOINT_DIR = "${AMOR_SCRATCH_DATA}/nonlinear_model_comparison"
DEFAULT_RESULTS_DIR = "${AMOR_SCRATCH_DATA}/mesh_generalization"
CHECKPOINT_NAME = DATASET_TAG + "_{model}_s{seed}_model.pt"

MODELS = ("AMOR", "FNO", "PCANet")
FEM_STRATEGIES = ("algebraic", "l2_sparse", "l2_dense", "pseudoinverse", "weighted_pseudoinverse")
STRATEGIES = ("dual_pinv",) + FEM_STRATEGIES

# Same values as AMOR/scripts/train_nonlinear_diffusion.py; used only when a
# missing checkpoint is trained here (--train_if_missing).
HYPERPARAMETERS = {
    'layers': 4,
    'width': 24,
    'k': 144,
    'fno_modes': (12, 12),
    'pcanet_hidden': 1024,
    'pcanet_depth': 5,
    'lr': 2e-3,
    'weight_decay': 1e-4,
    'max_grad_norm': 3.0,
    'epochs': 300,
    'early_stopping_patience': 50,
    'early_stopping_min_delta': 0.0,
    'batch_size': 32,
}

METRIC_NAME = (
    "per-sample relative L1/L2 of denormalized fields (training-split per-channel "
    "z-score undone), mean over samples"
)
NORMALIZATION = "per-channel z-score, mean/std over (sample, x, y) of the native training split, std + 1e-8"


# ============================================================
# Data, normalization, metric
# ============================================================

def load_dataset(data_path: str, num_samples=None) -> Tuple[np.ndarray, np.ndarray]:
    """Load (f, m) -> u from .npz: X (N, 2, H, W), Y (N, 1, H, W), float32."""
    data = np.load(data_path, allow_pickle=True)
    sl = slice(None) if num_samples is None else slice(0, int(num_samples))
    f = np.asarray(data['f'][sl], dtype=np.float32)
    m = np.asarray(data['m'][sl], dtype=np.float32)
    u = np.asarray(data['u'][sl], dtype=np.float32)
    X = np.stack([f, m], axis=1)
    Y = u[:, None, :, :]
    return X, Y


def channel_stats(X_train: np.ndarray, Y_train: np.ndarray):
    """Per-channel mean and std (+1e-8) over axes (0, 2, 3), shape (1, C, 1, 1)."""
    x_mean = X_train.mean(axis=(0, 2, 3), keepdims=True)
    x_std = X_train.std(axis=(0, 2, 3), keepdims=True) + 1e-8
    y_mean = Y_train.mean(axis=(0, 2, 3), keepdims=True)
    y_std = Y_train.std(axis=(0, 2, 3), keepdims=True) + 1e-8
    return x_mean, x_std, y_mean, y_std


def relative_errors_percent(Y_pred_n: np.ndarray, Y_true_n: np.ndarray,
                            y_mean=None, y_std=None) -> Dict[str, float]:
    """Mean per-sample relative L1/L2 (percent) of denormalized fields.

    Inputs are normalized fields (N, C, H, W); per-channel statistics broadcast
    over any grid. With ``y_mean``/``y_std`` None the fields are used as given.
    """
    pred = np.asarray(Y_pred_n, dtype=np.float64)
    true = np.asarray(Y_true_n, dtype=np.float64)
    if y_std is not None:
        pred = pred * y_std + y_mean
        true = true * y_std + y_mean
    n = pred.shape[0]
    diff = (pred - true).reshape(n, -1)
    true = true.reshape(n, -1)
    rel_l1 = np.abs(diff).sum(1) / (np.abs(true).sum(1) + 1e-10)
    rel_l2 = np.linalg.norm(diff, axis=1) / (np.linalg.norm(true, axis=1) + 1e-10)
    return {'rel_l1': float(rel_l1.mean() * 100.0), 'rel_l2': float(rel_l2.mean() * 100.0)}


def _predict(model, X: np.ndarray, device, batch_size: int) -> np.ndarray:
    loader = DataLoader(TensorDataset(torch.from_numpy(np.ascontiguousarray(X)).float()),
                        batch_size=batch_size, shuffle=False)
    model.eval()
    preds = []
    with torch.no_grad():
        for (xb,) in loader:
            preds.append(model(xb.to(device)).cpu().numpy())
    return np.concatenate(preds, axis=0)


def evaluate_model(model, X_n: np.ndarray, Y_n: np.ndarray, device, y_mean=None, y_std=None,
                   batch_size: int = 16) -> Dict[str, float]:
    """Per-sample denormalized relative L1/L2 (percent) on normalized arrays."""
    return relative_errors_percent(_predict(model, X_n, device, batch_size), Y_n, y_mean, y_std)


# ============================================================
# P1 FEM utilities for mesh-to-mesh transfer
#   A. Algebraic transfer / prolongation matrix
#   B. Target-space L2 projection (sparse solve)
#   C. Same L2 projection, dense scipy solve
#   D. Oversampled least-squares / pseudoinverse fit
#   D+. Weighted variant of D
# Field-independent matrices are cached per grid size.
# ============================================================

def _make_mesh(n):
    """UnitSquareMesh(n,n): (n+1)^2 nodes, 2*n^2 triangles on [0,1]^2."""
    def nid(i, j): return i * (n + 1) + j
    nodes = np.array([[i / n, j / n] for i in range(n + 1) for j in range(n + 1)], dtype=float)
    tris = []
    for i in range(n):
        for j in range(n):
            tris.append([nid(i, j), nid(i+1, j), nid(i+1, j+1)])
            tris.append([nid(i, j), nid(i+1, j+1), nid(i, j+1)])
    return nodes, np.array(tris, dtype=int), n


def _tri_area(v):
    return 0.5 * ((v[1, 0] - v[0, 0]) * (v[2, 1] - v[0, 1])
                - (v[2, 0] - v[0, 0]) * (v[1, 1] - v[0, 1]))


def _find_tri(n_mesh, x, y):
    xi = x * n_mesh; yi = y * n_mesh
    i = int(min(xi, n_mesh - 1)); j = int(min(yi, n_mesh - 1))
    fx = xi - i; fy = yi - j
    return 2 * (i * n_mesh + j) if (fx >= fy) else 2 * (i * n_mesh + j) + 1


def _bary(v, x, y):
    T = np.array([[v[1, 0] - v[0, 0], v[2, 0] - v[0, 0]],
                  [v[1, 1] - v[0, 1], v[2, 1] - v[0, 1]]])
    lm = np.linalg.solve(T, np.array([x - v[0, 0], y - v[0, 1]]))
    return np.array([1.0 - lm[0] - lm[1], lm[0], lm[1]])


def _clamp(val, lo=1e-10, hi=None):
    if hi is None: hi = 1.0 - lo
    return min(max(val, lo), hi)


def _eval_p1_batch(nodes, tris, n_mesh, coeffs, pts):
    """Evaluate P1 FEM function at many points."""
    out = np.empty(len(pts))
    for q, (x, y) in enumerate(pts):
        x = _clamp(x); y = _clamp(y)
        tid = _find_tri(n_mesh, x, y)
        tri = tris[tid]
        lm = _bary(nodes[tri], x, y)
        out[q] = float(lm @ coeffs[tri])
    return out


def _assemble_mass(nodes, tris):
    """Consistent P1 mass matrix M_ij = int phi_i phi_j dx."""
    N = len(nodes)
    rows, cols, vals = [], [], []
    for tri in tris:
        v = nodes[tri]
        A = abs(_tri_area(v))
        for p in range(3):
            for q in range(3):
                rows.append(tri[p]); cols.append(tri[q])
                vals.append(A / 12.0 * (2.0 if p == q else 1.0))
    return sp.csr_matrix((vals, (rows, cols)), shape=(N, N))


def _assemble_rhs(nodes_t, tris_t, nodes_s, tris_s, n_s, coeffs_s):
    """RHS for L2 projection: b_i = int u_s(x) phi_i^(t)(x) dx (3-pt edge-midpoint quadrature)."""
    b = np.zeros(len(nodes_t))
    for tri in tris_t:
        v = nodes_t[tri]
        A = abs(_tri_area(v))
        m01 = 0.5 * (v[0] + v[1]); m12 = 0.5 * (v[1] + v[2]); m20 = 0.5 * (v[2] + v[0])

        def _us(pt):
            x = _clamp(pt[0]); y = _clamp(pt[1])
            tid = _find_tri(n_s, x, y)
            t = tris_s[tid]; lm = _bary(nodes_s[t], x, y)
            return float(lm @ coeffs_s[t])

        u01 = _us(m01); u12 = _us(m12); u20 = _us(m20)
        b[tri[0]] += (A / 6.0) * (u01 + u20)
        b[tri[1]] += (A / 6.0) * (u01 + u12)
        b[tri[2]] += (A / 6.0) * (u12 + u20)
    return b


def _create_transfer_matrix(nodes_s, tris_s, n_s, nodes_t):
    """Prolongation matrix P (n_t x n_s): P[i,j] = barycentric weight of source node j for target node i."""
    nt, ns = len(nodes_t), len(nodes_s)
    rows, cols, vals = [], [], []
    for i, (x, y) in enumerate(nodes_t):
        x = _clamp(x); y = _clamp(y)
        tid = _find_tri(n_s, x, y)
        tri = tris_s[tid]; lm = _bary(nodes_s[tri], x, y)
        for k in range(3):
            rows.append(i); cols.append(tri[k]); vals.append(float(lm[k]))
    return sp.csr_matrix((vals, (rows, cols)), shape=(nt, ns))


@lru_cache(maxsize=None)
def _grid_to_mesh(n):
    """Treat n x n pixel grid as a P1 mesh: make_mesh(n-1) gives n^2 nodes, one per pixel."""
    return _make_mesh(n - 1)


@lru_cache(maxsize=None)
def _cached_transfer_matrix(n_src, n_tgt):
    nodes_s, tris_s, ns = _grid_to_mesh(n_src)
    nodes_t, _, _ = _grid_to_mesh(n_tgt)
    return _create_transfer_matrix(nodes_s, tris_s, ns, nodes_t)


@lru_cache(maxsize=None)
def _cached_mass(n):
    nodes, tris, _ = _grid_to_mesh(n)
    return _assemble_mass(nodes, tris)


@lru_cache(maxsize=None)
def _cached_sampling(n_src, n_tgt, nx_samp):
    """Sample points, source-mesh point locations, and target sampling matrix S_t (dense)."""
    nodes_t, tris_t, nt = _grid_to_mesh(n_tgt)
    xx = np.linspace(0.0, 1.0, nx_samp)
    pts = np.array([[x, y] for y in xx for x in xx])
    n_dofs = len(nodes_t)
    rows_S, cols_S, vals_S = [], [], []
    for q, (x, y) in enumerate(pts):
        x = _clamp(x); y = _clamp(y)
        tid = _find_tri(nt, x, y); tri = tris_t[tid]; lm = _bary(nodes_t[tri], x, y)
        for k in range(3):
            rows_S.append(q); cols_S.append(tri[k]); vals_S.append(float(lm[k]))
    S_t = sp.csr_matrix((vals_S, (rows_S, cols_S)), shape=(len(pts), n_dofs)).toarray()
    return pts, S_t


@lru_cache(maxsize=None)
def _cached_sampling_pinv(n_src, n_tgt, nx_samp):
    _, S_t = _cached_sampling(n_src, n_tgt, nx_samp)
    return la.pinv(S_t)


def _apply_transfer(model, X_test, Y_test, n_train, transfer_fn, device, batch_size,
                    y_mean=None, y_std=None):
    """Run model at n_train resolution (bilinear input), apply FEM transfer_fn to each output field."""
    n_test = X_test.shape[-1]
    if n_test != n_train:
        X_in = F.interpolate(torch.from_numpy(X_test).float(),
                             size=(n_train, n_train), mode='bilinear',
                             align_corners=False).numpy()
    else:
        X_in = X_test

    Y_pred_train = _predict(model, X_in, device, batch_size)  # (N, C, n_train, n_train)

    if n_test == n_train:
        Y_pred = Y_pred_train
    else:
        N, C = Y_pred_train.shape[:2]
        Y_pred = np.zeros((N, C, n_test, n_test), dtype=np.float32)
        for i in range(N):
            for c in range(C):
                Y_pred[i, c] = transfer_fn(Y_pred_train[i, c], n_train, n_test)

    return relative_errors_percent(Y_pred, Y_test, y_mean, y_std)


def strategy_algebraic(model, X_new, Y_new, n_train, device, batch_size=32, y_mean=None, y_std=None):
    """Method A: algebraic transfer via prolongation matrix."""
    def transfer(field, n_src, n_tgt):
        P = _cached_transfer_matrix(n_src, n_tgt)
        return (P @ field.flatten()).reshape(n_tgt, n_tgt).astype(np.float32)
    return _apply_transfer(model, X_new, Y_new, n_train, transfer, device, batch_size, y_mean, y_std)


def strategy_l2_sparse(model, X_new, Y_new, n_train, device, batch_size=32, y_mean=None, y_std=None):
    """Method B: target L2 projection via sparse mass-matrix solve."""
    def transfer(field, n_src, n_tgt):
        nodes_s, tris_s, ns = _grid_to_mesh(n_src)
        nodes_t, tris_t, _ = _grid_to_mesh(n_tgt)
        M_t = _cached_mass(n_tgt)
        b = _assemble_rhs(nodes_t, tris_t, nodes_s, tris_s, ns, field.flatten())
        return spla.spsolve(M_t, b).reshape(n_tgt, n_tgt).astype(np.float32)
    return _apply_transfer(model, X_new, Y_new, n_train, transfer, device, batch_size, y_mean, y_std)


def strategy_l2_dense(model, X_new, Y_new, n_train, device, batch_size=32, y_mean=None, y_std=None):
    """Method C: same L2 projection, dense scipy solve."""
    def transfer(field, n_src, n_tgt):
        nodes_s, tris_s, ns = _grid_to_mesh(n_src)
        nodes_t, tris_t, _ = _grid_to_mesh(n_tgt)
        M_t = _cached_mass(n_tgt)
        b = _assemble_rhs(nodes_t, tris_t, nodes_s, tris_s, ns, field.flatten())
        return la.solve(M_t.toarray(), b, assume_a="sym").reshape(n_tgt, n_tgt).astype(np.float32)
    return _apply_transfer(model, X_new, Y_new, n_train, transfer, device, batch_size, y_mean, y_std)


def strategy_pseudoinverse(model, X_new, Y_new, n_train, device, batch_size=32, y_mean=None, y_std=None,
                           nx_samp=41):
    """Method D: oversampled pseudoinverse fit."""
    def transfer(field, n_src, n_tgt):
        nodes_s, tris_s, ns = _grid_to_mesh(n_src)
        pts, _ = _cached_sampling(n_src, n_tgt, nx_samp)
        y_samp = _eval_p1_batch(nodes_s, tris_s, ns, field.flatten(), pts)
        return (_cached_sampling_pinv(n_src, n_tgt, nx_samp) @ y_samp).reshape(n_tgt, n_tgt).astype(np.float32)
    return _apply_transfer(model, X_new, Y_new, n_train, transfer, device, batch_size, y_mean, y_std)


def strategy_weighted_pseudoinverse(model, X_new, Y_new, n_train, device, batch_size=32, y_mean=None,
                                    y_std=None, nx_samp=41):
    """Method D+: weighted least-squares variant."""
    def transfer(field, n_src, n_tgt):
        nodes_s, tris_s, ns = _grid_to_mesh(n_src)
        pts, S_t = _cached_sampling(n_src, n_tgt, nx_samp)
        y_samp = _eval_p1_batch(nodes_s, tris_s, ns, field.flatten(), pts)
        dx = 1.0 / (nx_samp - 1)
        w = np.full(len(pts), dx * dx); Wsqrt = np.sqrt(w)
        return la.lstsq(S_t * Wsqrt[:, None], y_samp * Wsqrt)[0].reshape(n_tgt, n_tgt).astype(np.float32)
    return _apply_transfer(model, X_new, Y_new, n_train, transfer, device, batch_size, y_mean, y_std)


FEM_STRATEGY_FNS = {
    'algebraic': strategy_algebraic,
    'l2_sparse': strategy_l2_sparse,
    'l2_dense': strategy_l2_dense,
    'pseudoinverse': strategy_pseudoinverse,
    'weighted_pseudoinverse': strategy_weighted_pseudoinverse,
}


# ============================================================
# Decoder-mode interpolation with dual encoder (paper strategy)
# ============================================================

_BASIS_LEAVES = ("enc_components_t", "enc_mean", "dec_components", "dec_mean")


def _is_basis_key(key: str) -> bool:
    """State-dict entries that hold fixed bases/means (replaced on the target grid)."""
    return key.startswith("shared_fixed_basis.") or key.rsplit(".", 1)[-1] in _BASIS_LEAVES


def _resolved_factorized(model: AMOR) -> bool:
    """Factorized-weight flag as resolved by the blocks ('auto' resolved at construction)."""
    blk = model.block0 if model.block0 is not None else model.blocks[0]
    return bool(blk.use_factorized_weights)


def _amor_decoder_rows_and_means(model: AMOR):
    """Physical decoder rows Phi (k,D) and means, not dual encoder E."""
    k_in = int(getattr(model, "k_in", model.block0.k_in))
    k_out = int(getattr(model, "k_out", model.block1.k_out))
    if getattr(model, "shared_fixed_basis", None) is not None:
        h = model.shared_fixed_basis
        phi_in = h.in_comp.detach().cpu().numpy()[:k_in]
        mean_in = h.in_mean.detach().cpu().numpy()
        phi_out = h.out_comp.detach().cpu().numpy()[:k_out]
        mean_out = h.out_mean.detach().cpu().numpy()
    else:
        # block0 decodes with input Phi; transition (block1) decodes with output Phi
        phi_in = model.block0.dec_components.detach().cpu().numpy()[:k_in]
        mean_in = model.block0.dec_mean.detach().cpu().numpy()
        phi_out = model.block1.dec_components.detach().cpu().numpy()[:k_out]
        mean_out = model.block1.dec_mean.detach().cpu().numpy()
    return phi_in, mean_in, phi_out, mean_out


def _model_grid_hw(model):
    """(N, M) spatial size for AMOR/PCANet."""
    if hasattr(model, "N") and hasattr(model, "M"):
        return int(model.N), int(model.M)
    sh = getattr(model, "spatial_shape", None)
    if sh is not None and len(sh) >= 2:
        return int(sh[0]), int(sh[1])
    raise AttributeError("model has no N/M or spatial_shape")


def l2_projection(model, X_new, Y_new, X_train_orig, Y_train_orig,
                  target_res, device='cuda', batch_size=32, dual_encoder: bool = True,
                  return_model: bool = False, y_mean=None, y_std=None):
    """Interpolate decoder modes B to ``target_res``; dual encoder E = pinv(B).

    On equal-weight grids no mass renormalization is required. ``dual_encoder``
    (default True) sets ``encoder_components_ = pinv(B)`` so encode uses E, not B^T.
    ``X_train_orig``/``Y_train_orig`` are unused (kept for the call signature).
    With ``return_model`` the transferred model is returned; otherwise the
    per-sample relative L1/L2 (percent) on (X_new, Y_new), denormalized with
    ``y_mean``/``y_std`` when given.
    """
    if not isinstance(model, (AMOR, PCANet)):
        raise ValueError(f"L2 projection only works for AMOR/PCANet models, got {type(model)}")
    if isinstance(model, AMOR) and (model.trainable_basis or model.add_constant_mode or model.mass
                                    or model.use_film_conditioning):
        raise ValueError("L2 projection supports fixed Euclidean PCA bases without constant mode or FiLM")

    model.eval()
    N_train, M_train = _model_grid_hw(model)
    N_new, M_new = target_res

    # Physical decoder Phi (never dual E from enc_components_t)
    if isinstance(model, AMOR):
        enc_components_old, enc_mean_old, dec_components_old, dec_mean_old = _amor_decoder_rows_and_means(model)
        C_in = model.C_in
        C_out = model.C_out
        k_in = int(model.k_in)
        k_out = int(model.k_out)
    else:
        enc_components_old = model.enc_components_t.cpu().numpy().T  # (k_in, D_in)
        enc_mean_old = model.enc_mean.cpu().numpy()  # (D_in,)
        dec_components_old = model.dec_components.cpu().numpy()  # (k_out, D_out)
        dec_mean_old = model.dec_mean.cpu().numpy()  # (D_out,)
        C_in = model.C_in
        C_out = model.C_out
        k_in = model.k_in
        k_out = model.k_out

    # Reshape components to spatial dimensions
    enc_components_spatial = enc_components_old.reshape(k_in, C_in, N_train, M_train)
    dec_components_spatial = dec_components_old.reshape(k_out, C_out, N_train, M_train)
    enc_mean_spatial = enc_mean_old.reshape(C_in, N_train, M_train)
    dec_mean_spatial = dec_mean_old.reshape(C_out, N_train, M_train)

    def _resize(a):
        return F.interpolate(torch.from_numpy(a).float(), size=(N_new, M_new),
                             mode='bilinear', align_corners=False).numpy()

    enc_components_new_spatial = _resize(enc_components_spatial)
    dec_components_new_spatial = _resize(dec_components_spatial)
    enc_mean_new_spatial = _resize(enc_mean_spatial[None])[0]
    dec_mean_new_spatial = _resize(dec_mean_spatial[None])[0]

    D_in_new = C_in * N_new * M_new
    D_out_new = C_out * N_new * M_new

    enc_components_new = enc_components_new_spatial.reshape(k_in, D_in_new)
    dec_components_new = dec_components_new_spatial.reshape(k_out, D_out_new)
    enc_mean_new = enc_mean_new_spatial.reshape(D_in_new)
    dec_mean_new = dec_mean_new_spatial.reshape(D_out_new)

    # Dual encoder on equal-weight grid: E = pinv(B), B unchanged (no renormalization).
    if dual_encoder:
        E_in = np.linalg.pinv(enc_components_new).T.astype(np.float32)  # (k, D) rows
        E_out = np.linalg.pinv(dec_components_new).T.astype(np.float32)
        # pinv(B) is (D,k); rows = pinv(B).T -> (k,D). Check E B^T ~ I.
        err_in = float(np.linalg.norm(E_in @ enc_components_new.T - np.eye(k_in)))
        err_out = float(np.linalg.norm(E_out @ dec_components_new.T - np.eye(k_out)))
        print(f"grid dual: ||E_in B_in^T - I||_F={err_in:.3e}  ||E_out B_out^T - I||_F={err_out:.3e}", flush=True)
    else:
        E_in = E_out = None

    rb_new = PCAReducerMultiChannel()
    rb_new.shape_ = (N_new, M_new)
    rb_new.n_channels = C_in
    rb_new.out_channels = C_out

    # AMOR block0 has k_out=k_in and validates k_out <= pca_out.n_components_, so pca_out needs >= max(k_in, k_out).
    n_out_components = max(k_in, k_out)
    pca_in_new = PCA()
    pca_in_new.n_components_ = k_in
    pca_in_new.components_ = enc_components_new.astype(np.float32)
    pca_in_new.mean_ = enc_mean_new.astype(np.float32)
    pca_in_new.explained_variance_ratio_ = np.ones(k_in) / k_in  # placeholder values
    if E_in is not None:
        pca_in_new.encoder_components_ = E_in

    pca_out_new = PCA()
    pca_out_new.n_components_ = n_out_components
    if n_out_components > k_out:
        pad = np.zeros((n_out_components - k_out, D_out_new), dtype=np.float32)
        pca_out_new.components_ = np.concatenate([dec_components_new.astype(np.float32), pad], axis=0)
        if E_out is not None:
            pad_e = np.zeros((n_out_components - k_out, D_out_new), dtype=np.float32)
            pca_out_new.encoder_components_ = np.concatenate([E_out, pad_e], axis=0)
    else:
        pca_out_new.components_ = dec_components_new.astype(np.float32)
        if E_out is not None:
            pca_out_new.encoder_components_ = E_out
    pca_out_new.mean_ = dec_mean_new.astype(np.float32)
    pca_out_new.explained_variance_ratio_ = np.ones(n_out_components) / n_out_components  # placeholder values

    rb_new.pca_in = pca_in_new
    rb_new.pca_out = pca_out_new

    # Same architecture as the source model, bases from the target grid.
    if isinstance(model, AMOR):
        model_new = AMOR(
            width=model.width,
            rb=rb_new,
            k_in=k_in,
            k_out=k_out,
            layers=model.num_layers,
            dropout=0.0,
            init_scale=0.1,
            use_skip_connections=model.use_skip_connections,
            use_batch_norm=model.use_batch_norm,
            use_coordinates=model.use_coordinates,
            use_factorized_weights=_resolved_factorized(model),
            uniform_basis_blocks=model.uniform_basis_blocks,
            share_bases=model.share_bases,
        )
    else:
        n_linear = sum(1 for m in model.mlp if isinstance(m, torch.nn.Linear))
        model_new = PCANet(
            rb=rb_new,
            k_in=k_in,
            k_out=k_out,
            hidden=model.mlp[0].out_features,
            depth=n_linear - 1,
            dropout=0.0,
            init_scale=0.1,
        )

    # Transfer every learnable/non-basis entry; bases come from interpolated Phi / dual E.
    old_sd = model.state_dict()
    new_sd = model_new.state_dict()
    filtered = {k: v for k, v in old_sd.items() if k in new_sd and not _is_basis_key(k)}
    missing = sorted(k for k in new_sd if not _is_basis_key(k) and k not in filtered)
    unexpected = sorted(k for k in old_sd if not _is_basis_key(k) and k not in new_sd)
    if missing or unexpected:
        raise RuntimeError(f"transfer mismatch missing={missing[:8]} unexpected={unexpected[:8]}")
    model_new.load_state_dict(filtered, strict=False)
    if isinstance(model_new, PCANet) and E_in is not None:
        # PCANet encodes with enc_components_t (D, k); the dual encoder replaces B^T by E^T.
        with torch.no_grad():
            model_new.enc_components_t.copy_(torch.from_numpy(np.ascontiguousarray(E_in.T)))
    model_new = model_new.to(device)
    if return_model:
        return model_new
    return evaluate_model(model_new, X_new, Y_new, device, y_mean, y_std, batch_size=batch_size)


# ============================================================
# Checkpoints
# ============================================================

def _read_state_dict(path: str):
    """State dict from ``torch.save(model.state_dict())`` or a dict with ``model_state_dict``."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(blob, dict) and "model_state_dict" in blob:
        return blob["model_state_dict"]
    return blob


def _placeholder_reducer(grid: int, c_in: int, c_out: int, k_in: int, k_out: int) -> PCAReducerMultiChannel:
    """Zero-valued PCA reducer with the shapes of a fitted one; bases are loaded from the checkpoint."""
    d_in = c_in * grid * grid
    d_out = c_out * grid * grid
    rb = PCAReducerMultiChannel()
    rb.shape_ = (grid, grid)
    rb.n_channels = c_in
    rb.out_channels = c_out
    for attr, k, d in (("pca_in", k_in, d_in), ("pca_out", k_out, d_out)):
        pca = PCA()
        pca.n_components_ = k
        pca.components_ = np.zeros((k, d), dtype=np.float32)
        pca.mean_ = np.zeros(d, dtype=np.float32)
        pca.explained_variance_ratio_ = np.ones(k, dtype=np.float32) / k
        setattr(rb, attr, pca)
    return rb


def _check_load(model, state, path):
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"checkpoint {path} mismatch missing={list(missing)[:8]} "
                           f"unexpected={list(unexpected)[:8]}")


def amor_config_from_state(state) -> dict:
    """AMOR architecture implied by the state-dict keys and shapes."""
    keys = set(state)
    unsupported = [k for k in keys if "shared_enc_basis" in k or "shared_dec_basis" in k
                   or k.startswith("film_mlp") or k.endswith("enc_mass_diag")]
    if unsupported or ("block0.width_weights" not in keys and "block0.weight" not in keys):
        raise ValueError("checkpoint is not a fixed-basis AMOR with block0/block1 "
                         f"(unsupported keys: {sorted(unsupported)[:4]})")
    # Full 4D tensor 'weight' vs factorized 'width_weights' + 'mode_weight'
    # (ReducedBasisBlock._init_transformation_weights).
    factorized = "block0.mode_weight" in keys
    share_bases = "shared_fixed_basis.in_comp" in keys
    if share_bases:
        k_in, d_in = state["shared_fixed_basis.in_comp"].shape
        k_out, d_out = state["shared_fixed_basis.out_comp"].shape
    else:
        d_in, k_in = state["block0.enc_components_t"].shape
        k_out, d_out = state["block1.dec_components"].shape
    c_out, c_in = state["global_skip_proj.weight"].shape[:2]
    n_extra = len({k.split(".")[1] for k in keys if k.startswith("blocks.")})
    return {
        'width': int(state["lift.weight"].shape[0]),
        'k_in': int(k_in),
        'k_out': int(k_out),
        'd_in': int(d_in),
        'd_out': int(d_out),
        'c_in': int(c_in),
        'c_out': int(c_out),
        'layers': 2 + n_extra,
        'factorized': bool(factorized),
        'share_bases': bool(share_bases),
        'use_coordinates': "coord_embed.weight" in keys,
        'use_batch_norm': "block0.bn.weight" in keys,
    }


def load_amor(path: str, grid: int, device):
    state = _read_state_dict(path)
    cfg = amor_config_from_state(state)
    if cfg['d_in'] != cfg['c_in'] * grid * grid or cfg['d_out'] != cfg['c_out'] * grid * grid:
        raise ValueError(f"checkpoint basis size {cfg['d_in']}/{cfg['d_out']} does not match a "
                         f"{grid}x{grid} grid with C_in={cfg['c_in']}, C_out={cfg['c_out']}")
    model = AMOR(
        width=cfg['width'],
        rb=_placeholder_reducer(grid, cfg['c_in'], cfg['c_out'], cfg['k_in'], cfg['k_out']),
        k_in=cfg['k_in'],
        k_out=cfg['k_out'],
        layers=cfg['layers'],
        dropout=0.0,
        init_scale=0.1,
        use_skip_connections=True,
        use_batch_norm=cfg['use_batch_norm'],
        use_coordinates=cfg['use_coordinates'],
        use_factorized_weights=cfg['factorized'],
        share_bases=cfg['share_bases'],
    )
    _check_load(model, state, path)
    print(f"AMOR {path}: blocks={model.n_nonlocal_blocks()} width={cfg['width']} k_in={cfg['k_in']} "
          f"k_out={cfg['k_out']} factorized={cfg['factorized']} share_bases={cfg['share_bases']} "
          f"params={model.count_parameters()}", flush=True)
    return model.to(device).eval()


def load_pcanet(path: str, grid: int, device):
    state = _read_state_dict(path)
    d_in, k_in = state["enc_components_t"].shape
    k_out, d_out = state["dec_components"].shape
    linear_w = sorted((k for k in state if k.startswith("mlp.") and k.endswith(".weight")),
                      key=lambda k: int(k.split(".")[1]))
    hidden = int(state[linear_w[0]].shape[0])
    c_in, c_out = int(d_in) // (grid * grid), int(d_out) // (grid * grid)
    model = PCANet(
        rb=_placeholder_reducer(grid, c_in, c_out, int(k_in), int(k_out)),
        k_in=int(k_in),
        k_out=int(k_out),
        hidden=hidden,
        depth=len(linear_w) - 1,
        dropout=0.0,
        init_scale=0.1,
    )
    _check_load(model, state, path)
    print(f"PCANet {path}: k_in={k_in} k_out={k_out} hidden={hidden} depth={len(linear_w) - 1}", flush=True)
    return model.to(device).eval()


def make_fno():
    return FNO2d(
        in_channels=2,
        out_channels=1,
        width=HYPERPARAMETERS['width'],
        modes=HYPERPARAMETERS['fno_modes'],
        n_layers=HYPERPARAMETERS['layers'],
    )


def load_fno(path: str, grid: int, device):
    state = _read_state_dict(path)
    model = make_fno()
    _check_load(model, state, path)
    print(f"FNO {path}: params={model.count_parameters()}", flush=True)
    return model.to(device).eval()


LOADERS = {'AMOR': load_amor, 'FNO': load_fno, 'PCANet': load_pcanet}


def train_and_save(model_name: str, X_train_n, Y_train_n, X_val_n, Y_val_n, seed: int, out_path: str,
                   device, rb_cache: dict):
    """Train with AMOR.training.loop2d.train_model (trainer hyperparameters) and save the state dict."""
    if model_name in ('AMOR', 'PCANet') and 'rb' not in rb_cache:
        print("Fitting PCA on the training split...", flush=True)
        rb_cache['rb'] = PCAReducerMultiChannel(
            bc_weight=1.0, boundary_threshold=0.1, use_boundary_weighting=False,
            random_state=DATA_SEED,
        ).fit(X_train_n, Y_train_n)
    bs = HYPERPARAMETERS['batch_size']
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train_n).float(), torch.from_numpy(Y_train_n).float()),
        batch_size=bs, shuffle=True, generator=shuffle_generator(),
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val_n).float(), torch.from_numpy(Y_val_n).float()),
        batch_size=bs, shuffle=False,
    )
    apply_weight_seed(seed)
    if model_name == 'FNO':
        model = make_fno()
    else:
        rb = rb_cache['rb']
        k_in = min(HYPERPARAMETERS['k'], rb.pca_in.n_components_)
        k_out = min(HYPERPARAMETERS['k'], rb.pca_out.n_components_)
        if model_name == 'AMOR':
            model = AMOR(
                width=HYPERPARAMETERS['width'], rb=rb, k_in=k_in, k_out=k_out,
                layers=HYPERPARAMETERS['layers'], dropout=0.0, init_scale=0.1,
                use_skip_connections=True, use_batch_norm=False, use_coordinates=False,
                add_constant_mode=False, use_factorized_weights="auto",
            )
        else:
            model = PCANet(rb=rb, k_in=k_in, k_out=k_out, hidden=HYPERPARAMETERS['pcanet_hidden'],
                           depth=HYPERPARAMETERS['pcanet_depth'], dropout=0.0, init_scale=0.1)
    print(f"Training {model_name} (seed {seed})...", flush=True)
    best_val_loss, best_epoch, _ = train_model(model, train_loader, val_loader, device, HYPERPARAMETERS)
    print(f"  best val loss {best_val_loss:.4e} at epoch {best_epoch + 1}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.save(model.state_dict(), out_path)
    print(f"  saved {out_path}", flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# Driver
# ============================================================

def parse_args():
    p = argparse.ArgumentParser(description="Zero-shot mesh transfer on nonlinear diffusion.")
    p.add_argument('--strategies', nargs='+', choices=STRATEGIES, default=['dual_pinv'],
                   help="dual_pinv: interpolated decoder modes + dual encoder E=pinv(B) (paper). "
                        "Others: native-grid prediction followed by a P1 FEM transfer.")
    p.add_argument('--models', nargs='+', choices=MODELS, default=['AMOR'])
    p.add_argument('--data_path', default=DEFAULT_DATA_PATH,
                   help="Native-grid npz; the first --num_samples samples are split sequentially.")
    p.add_argument('--res_data_template', default=DEFAULT_RES_TEMPLATE,
                   help="Target-grid npz path with a {res} placeholder; all samples are test samples.")
    p.add_argument('--resolutions', nargs='+', type=int, default=[50, 75, 150, 200])
    p.add_argument('--num_samples', type=int, default=10000)
    p.add_argument('--seed', type=int, default=42,
                   help="Run seed: selects default checkpoint names, tags outputs, seeds training.")
    p.add_argument('--amor_checkpoint', default=None,
                   help=f"Default: {DEFAULT_CHECKPOINT_DIR}/{CHECKPOINT_NAME.format(model='AMOR', seed='{seed}')}")
    p.add_argument('--fno_checkpoint', default=None, help="Default: as --amor_checkpoint with model FNO.")
    p.add_argument('--pcanet_checkpoint', default=None, help="Default: as --amor_checkpoint with model PCANet.")
    p.add_argument('--train_if_missing', action='store_true',
                   help="Train a model whose checkpoint is missing; saved under --results_dir.")
    p.add_argument('--results_dir', default=DEFAULT_RESULTS_DIR)
    p.add_argument('--batch_size', type=int, default=16, help="Evaluation batch size.")
    return p.parse_args()


def _write_record(results_dir, record):
    name = (f"mesh_{record['model']}_{record['strategy']}_res{record['resolution']}"
            f"_s{record['seed']}.json")
    path = os.path.join(results_dir, name)
    with open(path, 'w') as f:
        json.dump(record, f, indent=2)
        f.write("\n")
    print(f"  wrote {path}", flush=True)


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}", flush=True)
    results_dir = expand(args.results_dir)
    os.makedirs(results_dir, exist_ok=True)
    data_path = expand(args.data_path)

    X, Y = load_dataset(data_path, args.num_samples)
    train_idx, val_idx, test_idx = sequential_split(len(X))
    x_mean, x_std, y_mean, y_std = channel_stats(X[train_idx], Y[train_idx])
    X_n = (X - x_mean) / x_std
    Y_n = (Y - y_mean) / y_std
    del X, Y
    X_test_n, Y_test_n = X_n[test_idx], Y_n[test_idx]
    train_res = int(X_n.shape[-1])
    print(f"{data_path}: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)} "
          f"grid={train_res}x{train_res}", flush=True)

    ckpt_args = {'AMOR': args.amor_checkpoint, 'FNO': args.fno_checkpoint, 'PCANet': args.pcanet_checkpoint}
    rb_cache = {}
    models = {}
    for name in args.models:
        path = ckpt_args[name] or os.path.join(DEFAULT_CHECKPOINT_DIR,
                                               CHECKPOINT_NAME.format(model=name, seed=args.seed))
        path = expand(path)
        if not os.path.isfile(path):
            if not args.train_if_missing:
                raise FileNotFoundError(f"{name} checkpoint not found: {path} (use --train_if_missing)")
            path = os.path.join(results_dir, CHECKPOINT_NAME.format(model=name, seed=args.seed))
            if not os.path.isfile(path):
                train_and_save(name, X_n[train_idx], Y_n[train_idx], X_n[val_idx], Y_n[val_idx],
                               args.seed, path, device, rb_cache)
        models[name] = (LOADERS[name](path, train_res, device), path)
    del X_n, Y_n, rb_cache

    common = {
        'seed': int(args.seed),
        'train_resolution': train_res,
        'train_data_path': data_path,
        'n_train': int(len(train_idx)),
        'metric': METRIC_NAME,
        'unit': 'percent',
        'normalization': NORMALIZATION,
        'split_rule': SPLIT_RULE,
    }

    # Native grid: identical for every strategy.
    for name, (model, ckpt) in models.items():
        errs = evaluate_model(model, X_test_n, Y_test_n, device, y_mean, y_std, batch_size=args.batch_size)
        print(f"{name} native {train_res}x{train_res}: rel_l1={errs['rel_l1']:.4f}% "
              f"rel_l2={errs['rel_l2']:.4f}%", flush=True)
        _write_record(results_dir, {
            'model': name, 'strategy': 'native', 'resolution': train_res,
            'test_rel_l1_percent': errs['rel_l1'], 'test_rel_l2_percent': errs['rel_l2'],
            'n_test': int(len(test_idx)), 'checkpoint': ckpt, 'data_path': data_path,
            'test_set': f"sequential test indices [{test_idx[0]}:{test_idx[-1] + 1}] of the first {args.num_samples}",
            **common,
        })
    del X_test_n, Y_test_n

    for res in args.resolutions:
        if res == train_res:
            continue
        res_path = expand(args.res_data_template).format(res=res)
        if not os.path.isfile(res_path):
            print(f"Missing {res_path}, skipping resolution {res}", flush=True)
            continue
        X_res, Y_res = load_dataset(res_path)
        X_res_n = (X_res - x_mean) / x_std
        Y_res_n = (Y_res - y_mean) / y_std
        del X_res, Y_res
        print(f"\nResolution {res}x{res}: n_test={len(X_res_n)}", flush=True)
        for name, (model, ckpt) in models.items():
            for strategy in args.strategies:
                if strategy == 'dual_pinv':
                    if name == 'FNO':
                        print("  FNO dual_pinv: not applicable (no reduced basis), skipped", flush=True)
                        continue
                    transferred = l2_projection(
                        model, X_res_n, Y_res_n, None, None,
                        target_res=(res, res), device=device, batch_size=args.batch_size,
                        dual_encoder=True, return_model=True,
                    )
                    errs = evaluate_model(transferred, X_res_n, Y_res_n, device, y_mean, y_std,
                                          batch_size=args.batch_size)
                    del transferred
                    if device.type == 'cuda':
                        torch.cuda.empty_cache()
                else:
                    errs = FEM_STRATEGY_FNS[strategy](model, X_res_n, Y_res_n, train_res, device,
                                                      batch_size=args.batch_size, y_mean=y_mean, y_std=y_std)
                print(f"  {name} {strategy}: rel_l1={errs['rel_l1']:.4f}% rel_l2={errs['rel_l2']:.4f}%",
                      flush=True)
                _write_record(results_dir, {
                    'model': name, 'strategy': strategy, 'resolution': int(res),
                    'test_rel_l1_percent': errs['rel_l1'], 'test_rel_l2_percent': errs['rel_l2'],
                    'n_test': int(len(X_res_n)), 'checkpoint': ckpt, 'data_path': res_path,
                    'test_set': f"all {len(X_res_n)} samples of the resolution file",
                    **common,
                })


if __name__ == '__main__':
    main()
