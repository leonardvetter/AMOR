#!/usr/bin/env python3
"""AMOR basis ablation on nonlinear diffusion (f,m)->u, frozen best config.

Training uses ``AMOR.training.loop2d``; split and seeding follow
``AMOR.data.splits.SPLIT_RULE`` (learned bases draw their random
initialization from the run seed); timings follow
``AMOR.training.protocol_timing``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch.utils.data import DataLoader, TensorDataset

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

from AMOR.paths import expand  # noqa: E402

from AMOR.models.amor import AMOR  # noqa: E402

from AMOR.models.PCAReducer import (  # noqa: E402
    PCAReducerMultiChannel,
    _pca_like_from_rows,
    fit_alternative_basis,
    fit_random_init_basis,
)
from AMOR.models.prior_cov import LowRankPriorCov  # noqa: E402
from AMOR.training.loop2d import l1_loss, train_model  # noqa: E402
from AMOR.training.protocol_timing import time_inference, timing_record  # noqa: E402

LEARNED = ("learned_qr", "learned_cayley")
FIXED = ("pca", "chebyshev", "legendre", "jacobi", "laplacian")
ALL = FIXED + LEARNED + ("dis",)

K_IN = K_OUT = 144
WIDTH, LAYERS = 24, 4
BATCH = 32


def finite_l1_loss(pred, target):
    """Relative L1 (``loop2d.l1_loss``); raises on a non-finite value."""
    loss = l1_loss(pred, target)
    if not torch.isfinite(loss):
        raise RuntimeError("non-finite loss")
    return loss

def _npz_str(d, key: str, default: str = "") -> str:
    if key not in d.files:
        return default
    v = d[key]
    if isinstance(v, np.ndarray):
        v = v.item() if v.ndim == 0 else v
    if isinstance(v, bytes):
        return v.decode()
    return str(v)


def load_data(path, num_samples):
    """Load (f, m) -> u on NxN grid. Operator: -div(exp(m) grad u) = f, u|dOmega=0."""
    d = np.load(path, mmap_mode="r")
    n = int(d["N"]) if "N" in d.files else int(d["nx"]) if "nx" in d.files else int(np.sqrt(d["f"].shape[-1]))
    f = np.asarray(d["f"][:num_samples], dtype=np.float32)
    m = np.asarray(d["m"][:num_samples], dtype=np.float32)
    u = np.asarray(d["u"][:num_samples], dtype=np.float32)
    if f.shape[-2:] != (n, n) or m.shape[-2:] != (n, n) or u.shape[-2:] != (n, n):
        raise ValueError(f"expected ({n},{n}) fields, got f{f.shape} m{m.shape} u{u.shape}")
    X = np.stack([f, m], axis=1)  # (S, 2, N, N)
    Y = u[:, np.newaxis, :, :]    # (S, 1, N, N)
    return X, Y, n


def rb_from_dis(path, Xtr, Ytr, k_in, k_out):
    from AMOR.models.dis_dual import assert_dual, encoder_from_cinv, phi_from_psi

    d = np.load(path)
    n = int(d["nx"]) if "nx" in d.files else int(d["N"]) if "N" in d.files else int(round(np.sqrt(Xtr.shape[2] * Xtr.shape[3])))
    ns = Xtr.shape[0]
    rb = PCAReducerMultiChannel()
    rb.n_channels, rb.out_channels = 2, 1
    rb.shape_, rb.output_shape_ = (n, n), (1, n, n)
    ortho = _npz_str(d, "ortho_metric")
    input_metric = _npz_str(d, "input_metric")
    use_cinv = ortho == "C_inv" or input_metric == "prior_cov" or "cov_V" in d.files
    cov = LowRankPriorCov.from_save_dict(d) if use_cinv and "cov_V" in d.files else None
    # When dual E is already stored, use all Φ/E rows (cov_rank only limits ψ→Φ migrate).
    k_in_eff = min(int(k_in), int(d["rows_in"].shape[0]))
    k_out_eff = min(int(k_out), int(d["rows_out"].shape[0]))
    rows_in = np.asarray(d["rows_in"][:k_in_eff], dtype=np.float64)
    rows_out = np.asarray(d["rows_out"][:k_out_eff], dtype=np.float64)
    x_mean = Xtr.reshape(ns, -1).mean(0)
    y_mean = Ytr.reshape(ns, -1).mean(0)

    if "rows_enc_in" in d.files:
        # New dual-encoder DIS: components_=Φ, encoder_components_=E; no whitening.
        E = np.asarray(d["rows_enc_in"][:k_in_eff], dtype=np.float64)
        assert_dual(E, rows_in, name="load DIS_in")
        rb.pca_in = _pca_like_from_rows(x_mean, rows_in, ns)
        rb.pca_in.encoder_components_ = E.astype(np.float32)
        print(f"DIS dual-encoder in({rows_in.shape[0]}) out({rows_out.shape[0]})", flush=True)
    elif use_cinv and cov is not None:
        # Migrate legacy ψ files → Φ / E on the fly.
        k_mig = min(k_in_eff, int(cov.rank))
        if k_mig < k_in_eff:
            print(f"clamp k_in {k_in_eff} → {k_mig} (cov_rank={cov.rank})", flush=True)
        rows_in = rows_in[:k_mig]
        phi = phi_from_psi(rows_in, cov)
        E = encoder_from_cinv(phi, cov)
        assert_dual(E, phi, name="migrate DIS_in")
        rb.pca_in = _pca_like_from_rows(x_mean, phi, ns)
        rb.pca_in.encoder_components_ = E.astype(np.float32)
        print(f"DIS migrated ψ→Φ/E in({phi.shape[0]}) cov_rank={cov.rank}", flush=True)
    else:
        rb.pca_in = _pca_like_from_rows(x_mean, rows_in, ns)
    rb.pca_out = _pca_like_from_rows(y_mean, rows_out, ns)
    # Output M_out = I ⇒ M-adjoint encoder = Φ_out (or rows_enc_out if stored).
    if "rows_enc_out" in d.files:
        rb.pca_out.encoder_components_ = np.asarray(d["rows_enc_out"][:k_out_eff], dtype=np.float32)
    else:
        rb.pca_out.encoder_components_ = np.asarray(rb.pca_out.components_, dtype=np.float32)
    rb.basis_type = "dis"
    rb.output_on_increment = False
    return rb


def fit_basis(bt, X, Y, k_in, k_out, rs, lap_p, ja, jb, dis_path=None):
    if bt == "dis":
        return rb_from_dis(dis_path, X, Y, k_in, k_out)
    if bt == "pca":
        rb = PCAReducerMultiChannel(svd_solver="randomized", random_state=rs).fit(
            X, Y, n_components_in=k_in, n_components_out=k_out,
        )
        rb.output_on_increment = False
        return rb
    if bt in LEARNED:
        return fit_random_init_basis(X, Y, random_state=rs, n_components_in=k_in, n_components_out=k_out)
    rb = fit_alternative_basis(X, Y, bt, random_state=rs, laplacian_periodic=lap_p,
                               jacobi_alpha=ja, jacobi_beta=jb,
                               n_components_in=k_in, n_components_out=k_out)
    rb.output_on_increment = False
    return rb


@torch.no_grad()
def eval_phys(model, loader, dev, ym, ys):
    ym, ys = torch.from_numpy(ym).float().to(dev), torch.from_numpy(ys).float().to(dev)
    model.eval()
    l1s, l2s = [], []
    for xb, yb in loader:
        xb, yb = xb.to(dev), yb.to(dev)
        pd, gt = model(xb) * ys + ym, yb * ys + ym
        diff = (pd - gt).reshape(pd.size(0), -1)
        gtf = gt.reshape(gt.size(0), -1)
        l1s.append((diff.abs().sum(1) / (gtf.abs().sum(1) + 1e-10)).cpu())
        l2s.append((diff.norm(dim=1) / (gtf.norm(dim=1) + 1e-10)).cpu())
    return torch.cat(l1s).mean().item() * 100, torch.cat(l2s).mean().item() * 100


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", default=expand("${AMOR_SCRATCH_DATA}/nonlinear_fvar_5_flen_0.2_mvar_1_mlen_0.3_big.npz"))  # rename path on a different cluster
    p.add_argument("--checkpoint_dir", default=expand("${AMOR_DATA_ROOT}/nonlinear_diffusion_basis"))
    p.add_argument("--basis_type", choices=ALL, default="pca")
    p.add_argument("--num_samples", type=int, default=10000)
    p.add_argument("--dis_rows_path", default=None)
    p.add_argument("--skip_if_exists", action="store_true")
    p.add_argument(
        "--tag",
        default=None,
        help="Filename tag (default: basis_type, or dis_k{k} when k≠144). "
             "Writes amor_nonlinear_{tag}_metrics.json / _best.pt",
    )
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--max_grad_norm", type=float, default=3.0)
    p.add_argument("--early_stopping_patience", type=int, default=50)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--k_in", type=int, default=K_IN)
    p.add_argument("--k_out", type=int, default=K_OUT)
    p.add_argument("--width", type=int, default=WIDTH)
    p.add_argument("--layers", type=int, default=LAYERS,
                   help="Total nonlocal blocks including transition (current semantics).")
    p.add_argument(
        "--use_factorized_weights",
        choices=("auto", "true", "false"),
        default="auto",
        help="Factorized T (default auto).",
    )
    p.add_argument("--laplacian_periodic", action=argparse.BooleanOptionalAction, default=False)
    args = p.parse_args()
    fact = {"auto": "auto", "true": True, "false": False}[args.use_factorized_weights]

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    tag_early = args.tag or args.basis_type
    mp_early = os.path.join(args.checkpoint_dir, f"amor_nonlinear_{tag_early}_s{args.seed}_metrics.json")
    if args.skip_if_exists and os.path.isfile(mp_early):
        print(f"Skip {mp_early}")
        return

    dev = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")

    X, Y, grid_n = load_data(args.data_path, args.num_samples)
    print(f"Loaded nonlinear diffusion: samples={len(X)} grid={grid_n}  map (f,m)->u", flush=True)
    n = len(X)
    from AMOR.data.splits import DATA_SEED, SPLIT_RULE, sequential_split
    tr, va, te = sequential_split(n)
    Xtr, Xva, Xte = X[tr], X[va], X[te]
    Ytr, Yva, Yte = Y[tr], Y[va], Y[te]
    Xm = Xtr.mean((0, 2, 3), keepdims=True)
    Xs = Xtr.std((0, 2, 3), keepdims=True) + 1e-8
    Ym = Ytr.mean((0, 2, 3), keepdims=True)
    Ys = Ytr.std((0, 2, 3), keepdims=True) + 1e-8
    Xtr = (Xtr - Xm) / Xs
    Xva = (Xva - Xm) / Xs
    Xte = (Xte - Xm) / Xs
    Ytr = (Ytr - Ym) / Ys
    Yva = (Yva - Ym) / Ys
    Yte = (Yte - Ym) / Ys

    from AMOR.data.splits import apply_weight_seed, shuffle_generator
    mk = lambda Xa, Ya, sh: DataLoader(
        TensorDataset(torch.from_numpy(Xa), torch.from_numpy(Ya)),
        batch_size=BATCH, shuffle=sh,
        generator=shuffle_generator() if sh else None,
    )
    tr, va, te = mk(Xtr, Ytr, True), mk(Xva, Yva, False), mk(Xte, Yte, False)

    dis_path = args.dis_rows_path or os.path.join(args.checkpoint_dir, "dis_rows.npz")
    learned = args.basis_type in LEARNED
    basis_seed = args.seed if learned else DATA_SEED
    rb = fit_basis(args.basis_type, Xtr, Ytr, args.k_in, args.k_out, basis_seed, False, 1.0, 1.0, dis_path)
    kin, kout = min(args.k_in, rb.pca_in.n_components_), min(args.k_out, rb.pca_out.n_components_)
    if hasattr(rb, "truncate"):
        rb.truncate(kin, kout)
    apply_weight_seed(args.seed)
    tag = args.tag
    if tag is None:
        tag = args.basis_type
        if args.basis_type == "dis" and (args.k_in != K_IN or args.k_out != K_OUT):
            tag = f"dis_k{kin}"
    model = AMOR(
        width=args.width, rb=rb, k_in=kin, k_out=kout, layers=args.layers, dropout=0.0, init_scale=0.1,
        use_skip_connections=True, use_batch_norm=False, use_coordinates=False,
        use_factorized_weights=fact,
        trainable_basis=learned,
        trainable_basis_param=args.basis_type.replace("learned_", "") if learned else "qr",
        share_bases=not learned,
    )
    model.to(dev)
    from AMOR.training.torch_utils import run_external_protocol
    n_params = sum(p.numel() for p in model.parameters())
    if run_external_protocol(
        model, tr, dev,
        lambda m, x, y: torch.nn.functional.l1_loss(m(x), y),
        {"entry": os.environ.get("AMOR_PROTOCOL_ENTRY", f"nl_AMOR_{tag}"),
         "dataset": tag, "model": "AMOR", "basis": args.basis_type,
         "params": n_params, "precision": "fp32",
         "block_checkpoint": os.environ.get("AMOR_BLOCK_CHECKPOINT", "0")},
    ):
        return
    n_blocks = model.n_nonlocal_blocks()
    print(
        f"AMOR ready tag={tag} k_in={kin} k_out={kout} layers={args.layers} "
        f"blocks={n_blocks} factorized={fact} params={n_params:,}",
        flush=True,
    )
    hp = {
        "lr": args.lr, "weight_decay": args.weight_decay, "epochs": args.epochs,
        "max_grad_norm": args.max_grad_norm, "early_stopping_patience": args.early_stopping_patience,
        "early_stopping_min_delta": 0.0,
    }
    best_val, be, epoch_times = train_model(model, tr, va, dev, hp, loss_fn=finite_l1_loss)
    be += 1
    ep_ran = len(epoch_times)
    tl1, tl2 = eval_phys(model, te, dev, Ym, Ys)
    timing = timing_record(epoch_times, time_inference(model, te, dev))
    summary = dict(dataset="nonlinear_diffusion", basis_type=args.basis_type, k_in=kin, k_out=kout,
                   width=args.width, layers=args.layers, n_blocks=n_blocks,
                   use_factorized_weights=str(fact),
                   num_params=n_params, batch_size=BATCH, epochs_ran=ep_ran, best_epoch=be,
                   best_val_loss=float(best_val), test_rel_l1=tl1, test_rel_l2=tl2,
                   dis_rows_path=dis_path if args.basis_type == "dis" else None,
                   tag=tag, seed=args.seed, split_rule=SPLIT_RULE, **timing)
    mp = os.path.join(args.checkpoint_dir, f"amor_nonlinear_{tag}_s{args.seed}_metrics.json")
    with open(mp, "w") as f:
        json.dump(summary, f, indent=2)
    torch.save({"model_state_dict": model.state_dict(), **summary},
               os.path.join(args.checkpoint_dir, f"amor_nonlinear_{tag}_s{args.seed}_best.pt"))
    print(summary)


if __name__ == "__main__":
    main()
