#!/usr/bin/env python3
"""
Faithful (Roseberry-style) derivative-informed subspace (DIS) basis for the
Helmholtz parametric map  m -> u = (u_real, u_imag), using the TRUE FEM Jacobian
exposed by the hippylib PDE problem (no surrogate).

Default input metric: Zahm option-2 prior_cov (GEVP Hφ = λ C^{-1} φ) on the
extraction grid. Output probes are J̃ z with z = C^{1/2} ξ (same low-rank prior).

Probe and observation spaces are the physical-domain grids the AMOR trainer sees
(``extract_to_grid`` / ``extract_vector_to_grid`` on BOX = [0, 3]²); the PML
layer is excluded on both sides:
  input:  P: grid m̃ (nx·nx) → PARAMETER DoFs, bilinear interpolation of the grid
          (as ``grid_to_parameter_vector``) on DoFs inside BOX and zero on PML
          DoFs, so perturbations are supported on the physical domain only;
  output: B: STATE DoFs → (u_real, u_imag) point values on the grid
          (``hp.assemblePointwiseObservation``, identical to
          ``extract_vector_to_grid`` for the P1 state).
With the trainer z-score x̃ = (m − μ_m)/σ_m, ũ_c = (u_c − μ_c)/σ_c, the model
Jacobian is J̃ = D_u^{-1} B J P D_x (D_x = σ_m I, D_u = diag(σ_real, σ_imag) per
channel) and J̃ᵀ = D_x Pᵀ Jᵀ Bᵀ D_u^{-1} (Euclidean transposes of DoF vectors).

All linearization states, the empirical prior covariance, and normalization
statistics come from the trainer's train split: indices
``sequential_split(min(n_file, num_samples))[0]``. Random probes and randomized
SVDs use ``DATA_SEED``.

Linearization states are m_full = grid_to_parameter_vector(m_grid), which
extends the grid field into the PML by linear extrapolation; the dataset stores
m on the physical grid only.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from AMOR.paths import expand  # noqa: E402

import argparse
import math
import os
import time

import numpy as np

os.environ.setdefault("XDG_CACHE_HOME", os.path.join("/tmp", f"dolfin_cache_{os.environ.get('USER','dv')}"))
os.makedirs(os.environ["XDG_CACHE_HOME"], exist_ok=True)

_AMOR_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(_AMOR_ROOT, "data")
sys.path.insert(0, DATA_DIR)

import dolfin as dl  # noqa: E402
import hippylib as hp  # noqa: E402
from mpi4py import MPI  # noqa: E402
from helmholtz_pde import (  # noqa: E402
    setup_helmholtz_problem,
    extract_vector_to_grid,
    grid_to_parameter_vector,
)
from AMOR.data.splits import DATA_SEED, SPLIT_RULE, sequential_split  # noqa: E402
from AMOR.models.prior_cov import LowRankPriorCov  # noqa: E402
from AMOR.models.dis_dual import (  # noqa: E402
    assert_dual,
    dual_residual_fro,
    encoder_from_cinv,
    encoder_from_sigma_phi,
    phi_from_psi,
)

SETTINGS = {
    "sigma_0.2_rho_0.4": dict(seed=0, nx=100, frequency=600, sigma=0.2, rho=0.4,
                   theta0=1.0, theta1=1.0, alpha=0.25 * math.pi, comm_mesh=MPI.COMM_SELF),
    "sigma_0.4_rho_0.2": dict(seed=0, nx=100, frequency=600, sigma=0.4, rho=0.2,
                     theta0=1.0, theta1=1.0, alpha=0.25 * math.pi, comm_mesh=MPI.COMM_SELF),
    "sigma_0.1_rho_0.6": dict(seed=0, nx=100, frequency=600, sigma=0.1, rho=0.6,
                     theta0=1.0, theta1=1.0, alpha=0.25 * math.pi, comm_mesh=MPI.COMM_SELF),
}
BOX = [0.0, 0.0, 3.0, 3.0]

# Frobenius residual ||E Φᵀ - I||_F above which the Monte-Carlo Σ-encoder is
# replaced by the exact C^{-1} encoder.
SIGMA_FALLBACK_FRO = 0.5


class HelmholtzJacobian:
    """True FEM Jacobian actions J v and J^T w at a fixed linearization point m."""

    def __init__(self, pde):
        self.pde = pde

    def relinearize(self, m):
        u = self.pde.generate_state()
        self.pde.solveFwd(u, [u, m, None])
        p = self.pde.generate_state()
        self.pde.setLinearizationPoint([u, m, p], gn_approx=True)

    def Jv(self, v):  # param -> state:  du = -A^{-1} C v
        rhs = self.pde.generate_state()
        self.pde.C.mult(v, rhs)
        rhs *= -1.0
        du = self.pde.generate_state()
        self.pde.solveIncremental(du, rhs, False)
        return du

    def Jtw(self, w):  # state -> param:  -C^T A^{-T} w
        p = self.pde.generate_state()
        self.pde.solveIncremental(p, w, True)
        out = self.pde.generate_parameter()
        self.pde.C.transpmult(p, out)
        out *= -1.0
        return out


def _set_param(pde, arr):
    v = pde.generate_parameter(); v.set_local(np.ascontiguousarray(arr)); v.apply(""); return v


def _physical_grid_points(nx: int, box) -> np.ndarray:
    """(nx·nx, 2) points (x, y) in the row-major order of ``extract_to_grid``."""
    x_coords = np.linspace(box[0], box[2], nx)
    y_coords = np.linspace(box[1], box[3], nx)
    X, Y = np.meshgrid(x_coords, y_coords)
    return np.column_stack([X.ravel(), Y.ravel()])


class GridObservation:
    """B: STATE DoFs → (u_real, u_imag) on the physical grid, channel-major (2·nx·nx,).

    hippylib orders the rows of the pointwise observation matrix as
    (target, component); ``apply`` / ``apply_t`` convert to and from the
    channel-major layout [u_real.ravel(), u_imag.ravel()] used by the trainer.
    """

    def __init__(self, Vh_state, nx: int, box):
        self.n_grid = int(nx * nx)
        self.B = hp.assemblePointwiseObservation(Vh_state, _physical_grid_points(nx, box))

    def apply(self, u_vec) -> np.ndarray:
        y = dl.Vector()
        self.B.init_vector(y, 0)
        self.B.mult(u_vec, y)
        yl = y.get_local()
        return np.concatenate([yl[0::2], yl[1::2]])

    def apply_t(self, w: np.ndarray, out_vec) -> None:
        w = np.asarray(w, dtype=np.float64).reshape(-1)
        n = self.n_grid
        yl = np.empty(2 * n, dtype=np.float64)
        yl[0::2] = w[:n]
        yl[1::2] = w[n:]
        y = dl.Vector()
        self.B.init_vector(y, 0)
        y.set_local(yl)
        y.apply("")
        self.B.transpmult(y, out_vec)


def physical_grid_to_param_matrix(Vh_param, nx: int, box, chunk: int = 512):
    """Sparse P (d_m, nx·nx): grid field → PARAMETER DoFs, zero rows on PML DoFs.

    Rows of DoFs inside ``box`` hold the bilinear weights of the
    RegularGridInterpolator used by ``grid_to_parameter_vector`` (evaluated on
    identity columns, so P m_grid reproduces it on those DoFs). Rows of DoFs
    outside ``box`` (PML) are zero: input perturbations are restricted to the
    physical domain. Returns (P, inside_mask).
    """
    import scipy.sparse as sp
    from scipy.interpolate import RegularGridInterpolator

    x_coords = np.linspace(box[0], box[2], nx)
    y_coords = np.linspace(box[1], box[3], nx)
    coords = Vh_param.tabulate_dof_coordinates().reshape((-1, 2))
    d_m = coords.shape[0]
    tol = 1e-9 * max(box[2] - box[0], box[3] - box[1])
    inside = (
        (coords[:, 0] >= box[0] - tol) & (coords[:, 0] <= box[2] + tol)
        & (coords[:, 1] >= box[1] - tol) & (coords[:, 1] <= box[3] + tol)
    )
    rows_in = np.nonzero(inside)[0]
    # (y, x) order for RegularGridInterpolator; clip removes round-off outside box.
    pts = np.column_stack([
        np.clip(coords[rows_in, 1], box[1], box[3]),
        np.clip(coords[rows_in, 0], box[0], box[2]),
    ])
    n_grid = int(nx * nx)
    blocks = []
    for j0 in range(0, n_grid, chunk):
        j1 = min(n_grid, j0 + chunk)
        vals = np.zeros((n_grid, j1 - j0), dtype=np.float64)
        vals[np.arange(j0, j1), np.arange(j1 - j0)] = 1.0
        interp = RegularGridInterpolator(
            (y_coords, x_coords), vals.reshape(nx, nx, j1 - j0), bounds_error=False, fill_value=None
        )
        blocks.append(sp.csr_matrix(interp(pts)))
    P_in = sp.hstack(blocks, format="csr")  # (n_inside, n_grid)
    embed = sp.csr_matrix(
        (np.ones(rows_in.size), (rows_in, np.arange(rows_in.size))), shape=(d_m, rows_in.size)
    )
    return (embed @ P_in).tocsr(), inside


def check_grid_maps(pde, Vh, obs, P, inside, m_grid, nx):
    """Check P against ``grid_to_parameter_vector`` (DoFs inside BOX) and B against
    ``extract_vector_to_grid`` at one state; raise on mismatch."""
    m_vec = grid_to_parameter_vector(Vh[hp.PARAMETER], m_grid, BOX)
    ref_m = m_vec.get_local()[inside]
    got_m = (P @ np.asarray(m_grid, dtype=np.float64).ravel())[inside]
    err_m = float(np.max(np.abs(got_m - ref_m))) / max(1.0, float(np.max(np.abs(ref_m))))
    u = pde.generate_state()
    pde.solveFwd(u, [u, m_vec, None])
    gr, gi = extract_vector_to_grid(hp.vector2Function(u, Vh[hp.STATE]), BOX, nx, nx)
    ref_u = np.concatenate([gr.ravel(), gi.ravel()])
    got_u = obs.apply(u)
    err_u = float(np.max(np.abs(got_u - ref_u))) / max(1e-30, float(np.max(np.abs(ref_u))))
    print(f"grid-map check: P rel err {err_m:.2e}, B rel err {err_u:.2e}", flush=True)
    if err_m > 1e-8 or err_u > 1e-8:
        raise RuntimeError(f"grid maps inconsistent with dataset extraction (P {err_m:.2e}, B {err_u:.2e})")


def collect_and_svd(
    jac,
    pde,
    Vh,
    k,
    m_grids,
    n_probes,
    rng,
    *,
    obs: GridObservation,
    P,
    nx: int,
    prior_cov: LowRankPriorCov | None,
    x_std_flat: np.ndarray,
    y_std_flat: np.ndarray,
):
    """Monte-Carlo probe estimators of E_m[J̃ᵀ J̃] and E_m[J̃ J̃ᵀ] on the physical grids.

    J̃ = D_u^{-1} B J P D_x (normalized grid coordinates, see module docstring).
      input:  a = C^{1/2} J̃ᵀ g,  g ~ N(0, I) on ũ (2·nx·nx); without prior_cov, a = J̃ᵀ g;
      output: b = J̃ z,  z = C^{1/2} ξ (or z = ξ without prior_cov), ξ ~ N(0, I) on m̃.
    SVD of the stacked rows (scaled by 1/sqrt(n_tot)) gives rows_in (ψ with
    prior_cov) and rows_out in normalized grid coordinates; squared singular
    values estimate the eigenvalues.
    """
    from AMOR.models.dis_mc_svd import ProbeMemmapStack

    n_grid = int(nx * nx)
    n_samples = int(m_grids.shape[0])
    n_tot = n_samples * n_probes
    scale = 1.0 / math.sqrt(max(1, n_tot))
    x_std = np.asarray(x_std_flat, dtype=np.float64).reshape(-1)
    y_std = np.asarray(y_std_flat, dtype=np.float64).reshape(-1)
    PT = P.T.tocsr()
    tmp = os.environ.get("DIS_MEMMAP_DIR", f"/tmp/helm_dis_{os.getpid()}")
    os.makedirs(tmp, exist_ok=True)
    tag = f"helm_dis_{os.getpid()}"
    stack_in = ProbeMemmapStack(os.path.join(tmp, f"{tag}_A.npy"), n_tot, n_grid)
    stack_out = ProbeMemmapStack(os.path.join(tmp, f"{tag}_B.npy"), n_tot, 2 * n_grid)
    t = time.time()
    try:
        for s in range(n_samples):
            m = grid_to_parameter_vector(Vh[hp.PARAMETER], m_grids[s], BOX)
            jac.relinearize(m)
            for _ in range(n_probes):
                g = rng.standard_normal(2 * n_grid)
                w = pde.generate_state()
                obs.apply_t(g / y_std, w)
                a = (PT @ jac.Jtw(w).get_local()) * x_std
                if prior_cov is not None:
                    a = prior_cov.apply_sqrt(a)
                stack_in.append(a * scale)
                xi = rng.standard_normal(n_grid)
                z = prior_cov.apply_sqrt(xi) if prior_cov is not None else xi
                v = _set_param(pde, P @ (z * x_std))
                stack_out.append(obs.apply(jac.Jv(v)) / y_std * scale)
            if (s + 1) % 8 == 0 or (s + 1) == n_samples:
                print(f"  sample {s+1}/{n_samples} ({time.time()-t:.1f}s)", flush=True)
        rows_in, ev_in = stack_in.finalize_svd(k, random_state=int(rng.integers(0, 2**31 - 1)))
        rows_out, ev_out = stack_out.finalize_svd(k, random_state=int(rng.integers(0, 2**31 - 1)))
    finally:
        stack_in.close(delete=True)
        stack_out.close(delete=True)
    return rows_in, ev_in, rows_out, ev_out


def sigma_phi_rows_grid(jac, pde, Vh, phi_rows, m_grids, *, obs, P, x_std_flat, y_std_flat):
    """Rows (avg_s J̃_sᵀ J̃_s) φ̃_j for every row φ̃_j, states outer, modes inner.

    J̃ᵀ J̃ φ̃ = σ_x Pᵀ Jᵀ Bᵀ( (B J P (σ_x φ̃)) / σ_u² ): φ̃ is a normalized grid
    direction, σ_x φ̃ the physical perturbation, and σ_u is applied per output
    channel. Same operator as the probes in ``collect_and_svd``.
    """
    phi = np.asarray(phi_rows, dtype=np.float64)
    x_std = np.asarray(x_std_flat, dtype=np.float64).reshape(-1)
    y_var = np.asarray(y_std_flat, dtype=np.float64).reshape(-1) ** 2
    PT = P.T.tocsr()
    v_dirs = [_set_param(pde, P @ (row * x_std)) for row in phi]
    out = np.zeros_like(phi)
    n_use = int(m_grids.shape[0])
    t = time.time()
    for s in range(n_use):
        m = grid_to_parameter_vector(Vh[hp.PARAMETER], m_grids[s], BOX)
        jac.relinearize(m)
        for j, v in enumerate(v_dirs):
            w_grid = obs.apply(jac.Jv(v)) / y_var
            w = pde.generate_state()
            obs.apply_t(w_grid, w)
            out[j] += (PT @ jac.Jtw(w).get_local()) * x_std
        print(f"  ΣΦ state {s + 1}/{n_use} ({time.time()-t:.1f}s)", flush=True)
    return out / float(n_use)


def _orthonormal_rows(rows):
    q, _ = np.linalg.qr(np.asarray(rows, dtype=np.float64).T, mode="reduced")
    return q.T


VARIANT_DATA = {
    "sigma_0.2_rho_0.4": expand("${AMOR_SCRATCH_DATA}/helmholtz_sigma_0.2_rho_0.4.npz"),  # rename path on a different cluster
    "sigma_0.4_rho_0.2": expand("${AMOR_SCRATCH_DATA}/helmholtz_sigma_0.4_rho_0.2.npz"),  # rename path on a different cluster
    "sigma_0.1_rho_0.6": expand("${AMOR_SCRATCH_DATA}/helmholtz_sigma_0.1_rho_0.6.npz"),  # rename path on a different cluster
}


def main():
    ap = argparse.ArgumentParser(description="Fit faithful Helmholtz DIS basis (true FEM Jacobian)")
    ap.add_argument("--variant", choices=list(SETTINGS), default="sigma_0.2_rho_0.4")
    ap.add_argument("--k_in", type=int, default=144)
    ap.add_argument("--k_out", type=int, default=144)
    ap.add_argument(
        "--num_samples",
        type=int,
        default=10000,
        help="first num_samples of the file, as in the trainer; the basis uses its train split only",
    )
    ap.add_argument(
        "--n_samples",
        type=int,
        default=-1,
        help="MC linearization points: first n_samples of the train split; <=0 = all train-split states",
    )
    ap.add_argument("--n_probes", type=int, default=6, help="random probes per sample")
    ap.add_argument("--data_path", default=None, help="override Helmholtz NPZ path")
    ap.add_argument(
        "--input_metric",
        choices=("prior_cov", "identity"),
        default="prior_cov",
    )
    ap.add_argument(
        "--cov_rank",
        type=int,
        default=128,
        help="SVD rank of the empirical covariance; the retained rank is at least k_in",
    )
    ap.add_argument("--cov_jitter_frac", type=float, default=1e-4)
    ap.add_argument("--encoder", choices=("sigma", "cinv"), default="sigma")
    ap.add_argument("--sigma_states", type=int, default=48, help="train states for ΣΦ average (<=0 = all used states)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny run to validate operator/signs")
    args = ap.parse_args()

    if args.smoke:
        args.k_in, args.k_out, args.n_samples, args.n_probes, args.sigma_states = 4, 4, 2, 4, 2

    rng = np.random.default_rng(DATA_SEED)

    settings = SETTINGS[args.variant]
    print(f"Setting up Helmholtz '{args.variant}' problem...", flush=True)
    Vh, pde, _, _ = setup_helmholtz_problem(settings)
    jac = HelmholtzJacobian(pde)
    nx = settings["nx"]
    n_grid = nx * nx

    data_path = expand(args.data_path) if args.data_path else VARIANT_DATA[args.variant]
    d = np.load(data_path, mmap_mode="r")
    n_all = int(d["m"].shape[0])
    n_load = n_all if args.num_samples is None or args.num_samples <= 0 else min(args.num_samples, n_all)
    tr_idx = sequential_split(n_load)[0]
    ntr = int(tr_idx.size)
    m_tr = np.asarray(d["m"][tr_idx], dtype=np.float64)
    if m_tr.shape[1:] != (nx, nx):
        raise SystemExit(f"dataset m grid {m_tr.shape[1:]} != ({nx},{nx})")
    # Trainer normalization: per-channel z-score over axes (0, 2, 3) of the train split
    # (X = m[:, None], Y = stack(u_real, u_imag)).
    Xm = float(m_tr.mean())
    Xs = float(m_tr.std()) + 1e-8
    y_std_c = [float(np.asarray(d[key][tr_idx], dtype=np.float64).std()) + 1e-8 for key in ("u_real", "u_imag")]
    x_std_flat = np.full(n_grid, Xs, dtype=np.float64)
    y_std_flat = np.concatenate([np.full(n_grid, y_std_c[0]), np.full(n_grid, y_std_c[1])])
    n_samples = ntr if args.n_samples is None or args.n_samples <= 0 else min(args.n_samples, ntr)
    m_grids = m_tr[:n_samples]
    print(
        f"Dataset {data_path}: num_samples={n_load}/{n_all}, train={ntr}, "
        f"linearization states={n_samples} (train split), sigma_m={Xs:.4e}, "
        f"sigma_u=({y_std_c[0]:.4e}, {y_std_c[1]:.4e})",
        flush=True,
    )

    prior_cov = None
    if args.input_metric == "prior_cov":
        m_z = ((m_tr - Xm) / Xs).reshape(ntr, -1)
        print(
            f"Fitting LowRankPriorCov on z-scored train m shape={m_z.shape} "
            f"rank=max({args.cov_rank}, k_in={args.k_in})",
            flush=True,
        )
        prior_cov = LowRankPriorCov.from_samples(
            m_z,
            rank=args.cov_rank,
            jitter_frac=args.cov_jitter_frac,
            random_state=DATA_SEED,
            min_rank=args.k_in,
        )
        del m_z

    ntot = n_samples * args.n_probes
    kmax = max(args.k_in, args.k_out)
    if ntot < kmax:
        raise SystemExit(f"n_samples*n_probes={ntot} < max(k_in,k_out)={kmax}; increase probing")

    print("Assembling physical-grid observation B and input map P ...", flush=True)
    obs = GridObservation(Vh[hp.STATE], nx, BOX)
    P, inside = physical_grid_to_param_matrix(Vh[hp.PARAMETER], nx, BOX)
    print(f"  PARAMETER DoFs inside BOX: {int(inside.sum())}/{inside.size}", flush=True)
    check_grid_maps(pde, Vh, obs, P, inside, m_grids[0], nx)

    print(
        f"Collecting DIS ({n_samples} samples x {args.n_probes} probes = {ntot}, "
        f"metric={args.input_metric})...",
        flush=True,
    )
    os.environ.setdefault(
        "DIS_MEMMAP_DIR",
        expand(f"${{AMOR_SCRATCH_DATA}}/helmholtz_{args.variant}_basis/_dis_scratch"),  # rename path on a different cluster
    )
    rows_in_raw, ev_in, rows_out_raw, ev_out = collect_and_svd(
        jac, pde, Vh, kmax, m_grids, args.n_probes, rng,
        obs=obs, P=P, nx=nx,
        prior_cov=prior_cov, x_std_flat=x_std_flat, y_std_flat=y_std_flat,
    )
    ev_in = ev_in[: args.k_in]

    if prior_cov is not None:
        psi = np.asarray(rows_in_raw[: args.k_in], dtype=np.float64)
        phi = phi_from_psi(psi, prior_cov)
        lam = np.asarray(ev_in, dtype=np.float64).reshape(-1)[: phi.shape[0]]
        if args.encoder == "sigma":
            n_sig = n_samples if args.sigma_states <= 0 else min(args.sigma_states, n_samples)
            print(f"Building Helmholtz E = Λ^{{-1}}(Σ Φ)ᵀ over {n_sig} train states …", flush=True)
            sigma_phi = sigma_phi_rows_grid(
                jac, pde, Vh, phi, m_grids[:n_sig],
                obs=obs, P=P, x_std_flat=x_std_flat, y_std_flat=y_std_flat,
            )
            rows_enc_in = encoder_from_sigma_phi(sigma_phi, lam)
            assert_dual(rows_enc_in, phi, name="helm DIS_in sigma")
            err_fro = dual_residual_fro(rows_enc_in, phi)
            if err_fro > SIGMA_FALLBACK_FRO:
                print(
                    f"ΣΦ residual ||EΦᵀ-I||_F={err_fro:.3e} > {SIGMA_FALLBACK_FRO} → fallback E=Φᵀ C^{{-1}}",
                    flush=True,
                )
                rows_enc_in = encoder_from_cinv(phi, prior_cov)
                assert_dual(rows_enc_in, phi, name="helm DIS_in cinv_fallback")
                dis_version = "dual_encoder_cinv_fallback"
            else:
                dis_version = "dual_sigma"
        else:
            rows_enc_in = encoder_from_cinv(phi, prior_cov)
            assert_dual(rows_enc_in, phi, name="helm DIS_in cinv")
            dis_version = "dual_encoder_cinv"
        rows_in = phi
    else:
        rows_in = _orthonormal_rows(rows_in_raw[: args.k_in])
        rows_enc_in = rows_in
        dis_version = "euclidean_dual"

    ev_out = ev_out[: args.k_out]
    # Output: M_out = I on the extraction grid ⇒ Euclidean M-orthonormal = QR.
    rows_out = _orthonormal_rows(rows_out_raw[: args.k_out])
    rows_enc_out = rows_out  # M=I ⇒ E=Φ

    out = args.out or expand(
        f"${{AMOR_SCRATCH_DATA}}/helmholtz_{args.variant}_basis/dis_rows_{args.variant}_dual_sigma.npz"
    )
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    payload = dict(
        rows_in=np.asarray(rows_in, dtype=np.float32),
        rows_enc_in=np.asarray(rows_enc_in, dtype=np.float32),
        rows_out=np.asarray(rows_out, dtype=np.float32),
        rows_enc_out=np.asarray(rows_enc_out, dtype=np.float32),
        eigvals_in=ev_in,
        eigvals_out=ev_out,
        nx=nx,
        c_in=1,
        c_out=2,
        variant=args.variant,
        n_samples=n_samples,
        n_probes=args.n_probes,
        from_dataset=True,
        rows_normalized=True,
        input_metric=np.asarray(args.input_metric),
        ortho_metric=np.asarray("C_inv" if prior_cov is not None else "I"),
        mass_whiten=np.asarray("none"),
        dis_version=np.asarray(dis_version),
        prior_kind=np.asarray("lowrank" if prior_cov is not None else "none"),
        output_probe=np.asarray("C_sqrt_xi" if prior_cov is not None else "standard_normal"),
        probe_domain=np.asarray("physical grid BOX=[0,3]^2 (input: PML DoFs fixed; output: grid point values)"),
        jacobian_coords=np.asarray("normalized: J~ = diag(1/sigma_u) B J P diag(sigma_x)"),
        x_std_flat=np.asarray(x_std_flat, dtype=np.float32),
        y_std_flat=np.asarray(y_std_flat, dtype=np.float32),
        data_path=np.asarray(data_path),
        split_rule=np.asarray(SPLIT_RULE),
        num_samples=np.int64(n_load),
        n_train=np.int64(ntr),
        data_seed=np.int64(DATA_SEED),
    )
    if prior_cov is not None:
        payload.update(prior_cov.save_dict())
    np.savez_compressed(out, **payload)
    print(f"rows_in(Φ) {rows_in.shape} rows_enc_in(E) {np.asarray(rows_enc_in).shape} rows_out {rows_out.shape}", flush=True)
    print(f"eig_in[:5]={ev_in[:5]}  eig_out[:5]={ev_out[:5]}  version={dis_version}", flush=True)
    if prior_cov is not None:
        print(f"cov_rank={prior_cov.rank}", flush=True)
    print(f"Saved: {out}", flush=True)


if __name__ == "__main__":
    main()
