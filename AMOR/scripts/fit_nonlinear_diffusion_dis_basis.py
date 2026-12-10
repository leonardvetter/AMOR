#!/usr/bin/env python3
"""Fit Roseberry DIS rows using the FiPy Jacobian from generate_nonlinear_diffusion.py.

Default: Zahm option-2 prior_cov. Dual encoder E = Λ^{-1}(Σ Φ)ᵀ from averaged J^*J.

All states (Jacobian linearization points, empirical prior covariance, and
normalization statistics) come from the train split of the AMOR trainer:
indices ``sequential_split(min(n_file, num_samples))[0]`` of the first
``num_samples`` samples. Random probes, state subsets, and randomized SVDs use
``DATA_SEED``. The basis is fit in the z-scored coordinates the model sees.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from AMOR.paths import expand  # noqa: E402
from AMOR.data.splits import DATA_SEED, SPLIT_RULE, sequential_split  # noqa: E402
from AMOR.models.nonlinear_diffusion_jacobian import (  # noqa: E402
    NonlinearDiffusionJacobian,
    fit_dis_rows_from_data,
)
from AMOR.models.dis_basis_utils import channel_std_flat  # noqa: E402
from AMOR.models.dis_mc_svd import resolve_n_states  # noqa: E402
from AMOR.models.prior_cov import LowRankPriorCov  # noqa: E402
from AMOR.models.dis_dual import (  # noqa: E402
    assert_dual,
    build_dual_encoder_from_sigma,
    dual_residual_fro,
    encoder_from_cinv,
    m_orthonormalize_rows,
    phi_from_psi,
)

# Frobenius residual ||E Φᵀ - I||_F above which the Monte-Carlo Σ-encoder is
# replaced by the exact C^{-1} encoder.
SIGMA_FALLBACK_FRO = 0.5


def _make_jtj_avg_nl(
    f_dis: np.ndarray,
    m_dis: np.ndarray,
    n: int,
    L: float,
    x_std_flat: np.ndarray,
    y_std_flat: np.ndarray,
    max_states: int,
):
    """Return apply_jtj(φ̃) = avg_i J̃_i^* J̃_i φ̃ in z-scored (f, m) coordinates.

    Model coordinates: x̃ = (x − μ_x)/σ_x, ũ = (u − μ_u)/σ_u (per channel,
    flattened per DoF). With D_x = diag(σ_x), D_u = diag(σ_u) the model Jacobian
    is J̃ = D_u^{-1} J D_x: a normalized direction φ̃ is the physical
    perturbation δx = σ_x ⊙ φ̃, and J̃ φ̃ = (J (σ_x ⊙ φ̃)) / σ_u. Hence
      J̃ᵀ J̃ φ̃ = σ_x ⊙ Jᵀ( (J (σ_x ⊙ φ̃)) / σ_u² ),
    the same operator whose C^{1/2}-whitened MC estimate yields ψ and Λ in
    ``fit_dis_rows_from_data``. States: a ``DATA_SEED`` subset of the train split.
    """
    rng = np.random.default_rng([DATA_SEED, 1])
    ntr = f_dis.shape[0]
    s = min(int(max_states), ntr) if max_states > 0 else ntr
    idx = np.arange(ntr) if s == ntr else rng.choice(ntr, size=s, replace=False)
    jac = NonlinearDiffusionJacobian(n, L=L)
    x_std = np.asarray(x_std_flat, dtype=np.float64).reshape(-1)
    y_std = np.asarray(y_std_flat, dtype=np.float64).reshape(-1)
    d = n * n

    def apply_jtj(phi_flat: np.ndarray) -> np.ndarray:
        phi = np.asarray(phi_flat, dtype=np.float64).reshape(-1)
        dx = phi * x_std  # normalized direction → physical perturbation
        vf, vm = dx[:d], dx[d:]
        acc = np.zeros_like(phi)
        for i in idx:
            jac.set_state(f_dis[i], m_dis[i].reshape(n, n))
            w = jac.Jv(vf, vm) / (y_std * y_std)  # D_u^{-2} J D_x φ̃
            gf, gm = jac.Jtw(w)
            acc += np.concatenate([gf, gm]) * x_std  # D_x Jᵀ (·)
        return acc / float(len(idx))

    return apply_jtj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default=expand("${AMOR_SCRATCH_DATA}/nonlinear_fvar_5_flen_0.2_mvar_1_mlen_0.3_big.npz"))
    ap.add_argument(
        "--num_samples",
        type=int,
        default=10000,
        help="first num_samples of the file, as in the trainer; the basis uses its train split only",
    )
    ap.add_argument("--k_in", type=int, default=144)
    ap.add_argument("--k_out", type=int, default=144)
    ap.add_argument("--n_states", type=int, default=-1, help="train states for MC probes (<=0 = all train)")
    ap.add_argument("--n_probes", type=int, default=6)
    ap.add_argument("--memmap_dir", default=None)
    ap.add_argument("--input_metric", choices=("prior_cov", "identity"), default="prior_cov")
    ap.add_argument(
        "--cov_rank",
        type=int,
        default=128,
        help="SVD rank of the empirical covariance; the retained rank is at least k_in",
    )
    ap.add_argument("--cov_jitter_frac", type=float, default=1e-4)
    ap.add_argument("--sigma_states", type=int, default=64, help="train states for ΣΦ average (<=0 = all train)")
    ap.add_argument("--encoder", choices=("sigma", "cinv"), default="sigma")
    ap.add_argument("--out", default=expand("${AMOR_DATA_ROOT}/nonlinear_diffusion_basis/dis_rows.npz"))
    args = ap.parse_args()

    d = np.load(args.data_path, mmap_mode="r")
    n_all = int(d["f"].shape[0])
    n_load = n_all if args.num_samples is None or args.num_samples <= 0 else min(args.num_samples, n_all)
    tr_idx = sequential_split(n_load)[0]
    ntr = int(tr_idx.size)
    f_dis = np.asarray(d["f"][tr_idx], dtype=np.float64).reshape(ntr, -1)
    m_dis = np.asarray(d["m"][tr_idx], dtype=np.float64).reshape(ntr, -1)
    u_tr = np.asarray(d["u"][tr_idx], dtype=np.float64)
    n = int(d["N"]) if "N" in d.files else int(round(np.sqrt(f_dis.shape[1])))
    L = float(d["L"]) if "L" in d.files else 1.0

    # Trainer normalization: per-channel z-score over axes (0, 2, 3) of the train split.
    X = np.stack([f_dis.reshape(ntr, n, n), m_dis.reshape(ntr, n, n)], axis=1)
    Y = u_tr.reshape(ntr, 1, n, n)
    x_std = X.std((0, 2, 3), keepdims=True) + 1e-8
    y_std = Y.std((0, 2, 3), keepdims=True) + 1e-8
    x_std_flat = channel_std_flat(x_std, 2, n * n)
    y_std_flat = channel_std_flat(y_std, 1, n * n)
    del u_tr, Y

    n_states = resolve_n_states(ntr, args.n_states)

    prior_cov = None
    if args.input_metric == "prior_cov":
        Xm = X.mean((0, 2, 3), keepdims=True)
        X_z = ((X - Xm) / x_std).reshape(ntr, -1)
        print(
            f"Fitting LowRankPriorCov on z-scored train X_z={X_z.shape} "
            f"rank=max({args.cov_rank}, k_in={args.k_in})",
            flush=True,
        )
        prior_cov = LowRankPriorCov.from_samples(
            X_z,
            rank=args.cov_rank,
            jitter_frac=args.cov_jitter_frac,
            random_state=DATA_SEED,
            min_rank=args.k_in,
        )
        del X_z
    del X

    print(
        f"Fitting DIS: N={n}, L={L}, k_in={args.k_in}, k_out={args.k_out}, "
        f"num_samples={n_load}/{n_all}, train={ntr}, states={n_states}/{ntr}, probes={args.n_probes}, "
        f"metric={args.input_metric}, encoder={args.encoder}",
        flush=True,
    )
    if n_states * args.n_probes < max(args.k_in, args.k_out):
        raise SystemExit(f"n_states*n_probes={n_states * args.n_probes} < max(k_in,k_out)")

    memmap_dir = args.memmap_dir or os.environ.get(
        "DIS_MEMMAP_DIR", expand("${AMOR_DATA_ROOT}/nonlinear_diffusion_basis/_dis_scratch")
    )
    # Probes use the normalized Jacobian J̃ = D_u^{-1} J D_x for both metrics,
    # so rows_in / rows_out are in z-scored coordinates.
    rows_in, ev_in, rows_out, ev_out = fit_dis_rows_from_data(
        f_dis, m_dis, args.k_in, args.k_out, n_states, args.n_probes, DATA_SEED,
        L=L, memmap_dir=memmap_dir,
        prior_cov=prior_cov,
        x_std_flat=x_std_flat,
        y_std_flat=y_std_flat,
    )

    if prior_cov is None:
        rows_in = m_orthonormalize_rows(rows_in)
        rows_out = m_orthonormalize_rows(rows_out)
        rows_enc_in = rows_in
        rows_enc_out = rows_out
        ortho_metric = "I"
        dis_version = "euclidean_dual"
    else:
        psi = np.asarray(rows_in, dtype=np.float64)
        phi = phi_from_psi(psi, prior_cov)
        lam = np.asarray(ev_in, dtype=np.float64).reshape(-1)[: phi.shape[0]]
        if args.encoder == "sigma":
            apply_jtj = _make_jtj_avg_nl(
                f_dis, m_dis, n, L, x_std_flat, y_std_flat, args.sigma_states
            )
            print("Building E = Λ^{-1}(Σ Φ)ᵀ from averaged J̃^*J̃ …", flush=True)
            rows_enc_in = build_dual_encoder_from_sigma(
                phi, lam, apply_jtj, name="DIS_in sigma"
            )
            err_fro = dual_residual_fro(rows_enc_in, phi)
            if err_fro > SIGMA_FALLBACK_FRO:
                print(
                    f"ΣΦ dual residual ||EΦᵀ-I||_F={err_fro:.3e} > {SIGMA_FALLBACK_FRO} "
                    "→ fallback E=Φᵀ C^{-1}",
                    flush=True,
                )
                rows_enc_in = encoder_from_cinv(phi, prior_cov)
                assert_dual(rows_enc_in, phi, name="DIS_in cinv_fallback")
                dis_version = "dual_encoder_cinv_fallback"
            else:
                dis_version = "dual_sigma"
        else:
            rows_enc_in = encoder_from_cinv(phi, prior_cov)
            assert_dual(rows_enc_in, phi, name="DIS_in cinv")
            dis_version = "dual_encoder_cinv"
        rows_in = phi
        rows_out = m_orthonormalize_rows(rows_out)  # M_out = I
        rows_enc_out = rows_out  # M-adjoint = Φ when M=I
        ortho_metric = "C_inv"

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    payload = dict(
        rows_in=np.asarray(rows_in, dtype=np.float32),
        rows_enc_in=np.asarray(rows_enc_in, dtype=np.float32),
        rows_out=np.asarray(rows_out, dtype=np.float32),
        rows_enc_out=np.asarray(rows_enc_out, dtype=np.float32),
        eigvals_in=ev_in,
        eigvals_out=ev_out,
        nx=n,
        c_in=2,
        c_out=1,
        n_states=n_states,
        n_probes=args.n_probes,
        rows_normalized=True,
        x_std_flat=x_std_flat.astype(np.float32),
        y_std_flat=y_std_flat.astype(np.float32),
        input_metric=np.asarray(args.input_metric),
        ortho_metric=np.asarray(ortho_metric),
        mass_whiten=np.asarray("none"),
        dis_version=np.asarray(dis_version),
        output_probe=np.asarray("C_sqrt_xi" if prior_cov is not None else "standard_normal"),
        jacobian_coords=np.asarray("normalized: J~ = diag(1/sigma_u) J diag(sigma_x)"),
        data_path=np.asarray(args.data_path),
        split_rule=np.asarray(SPLIT_RULE),
        num_samples=np.int64(n_load),
        n_train=np.int64(ntr),
        data_seed=np.int64(DATA_SEED),
    )
    if prior_cov is not None:
        payload.update(prior_cov.save_dict())
    np.savez_compressed(args.out, **payload)
    print(
        f"Saved {args.out}  Φ={np.asarray(rows_in).shape} E={np.asarray(rows_enc_in).shape} "
        f"out={np.asarray(rows_out).shape} version={dis_version}"
        + (f" cov_rank={prior_cov.rank}" if prior_cov is not None else ""),
        flush=True,
    )


if __name__ == "__main__":
    main()
