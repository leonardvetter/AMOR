# Mesh generalization

Zero-shot transfer of a trained nonlinear-diffusion operator from its native
100x100 training grid to other grids, without retraining.

## Default protocol (strategy `dual_pinv`)

- Model: one AMOR checkpoint trained on the (l_m, l_f) = (0.3, 0.2) dataset
  (`AMOR/scripts/train_nonlinear_diffusion.py`, n_s = 7000 training samples).
  The architecture (width, k_in, k_out, number of blocks, full or factorized
  weights, shared bases) is read from the state-dict keys and shapes; loading
  fails on any missing or unexpected key.
- Native data: first 10000 samples of the native-grid file, split
  sequentially 70/20/10 (`AMOR.data.splits.sequential_split`): train
  [0:7000], validation [7000:9000], test [9000:10000].
- Normalization: per-channel z-score with mean/std over (sample, x, y) of the
  native training split (std + 1e-8). The same statistics are applied on every
  grid.
- Transfer: decoder modes and means are bilinearly interpolated to the target
  grid, B = P Phi_1, and the encoder is the dual E = (B^T B)^{-1} B^T = pinv(B)
  (`l2_projection(..., dual_encoder=True)`). All samples of a target-grid file
  are test samples.
- Metric: per-sample relative L1 and L2 of the denormalized fields
  (sum|pred - true| / sum|true| over the flattened field), mean over samples,
  in percent.

## Optional strategies

`algebraic`, `l2_sparse`, `l2_dense`, `pseudoinverse`, `weighted_pseudoinverse`:
the model is evaluated on the native grid (bilinearly resampled input) and
each predicted field is transferred to the target grid with a P1
finite-element operator (prolongation matrix, L2 projection with sparse or
dense solve, oversampled least-squares fit, weighted least-squares fit).
They apply to AMOR, FNO and PCANet. `dual_pinv` applies to AMOR and PCANet
(FNO is skipped). `l2_dense` assembles a dense target mass matrix
((N^2)^2 entries) and is impractical at 150x150 and above.

## Inputs

Under `$AMOR_SCRATCH_DATA` (see `AMOR/paths.py`):

- `nonlinear_fvar_5_flen_0.2_mvar_1_mlen_0.3_big.npz` (native 100x100 grid, at least 10000 samples)
- `nonlinear_fvar_5_flen_0.2_mvar_1_mlen_0.3_res{50,75,150,200}.npz` (test sets; missing files are skipped)
- `nonlinear_model_comparison/fvar_5_flen_0.2_mvar_1_mlen_0.3_AMOR_s42_model.pt`
  (and `_FNO_`/`_PCANet_` for those models). Either a plain `state_dict` or a
  dict with `model_state_dict`.

Data files are written by `AMOR/data/generate_nonlinear_diffusion.py`
(`nonlinear_fvar_{fvar:g}_flen_{flen:g}_mvar_{mvar:g}_mlen_{mlen:g}[_suffix].npz`).

## Run

```bash
# paper protocol: AMOR, dual_pinv, 50/75/150/200
python3 AMOR/mesh_generalization/run_mesh_generalization.py

# FEM strategies for several models
python3 AMOR/mesh_generalization/run_mesh_generalization.py \
    --models AMOR FNO PCANet --strategies dual_pinv algebraic l2_sparse
```

| Argument | Default |
|---|---|
| `--strategies` | `dual_pinv` (choices: `dual_pinv algebraic l2_sparse l2_dense pseudoinverse weighted_pseudoinverse`) |
| `--models` | `AMOR` (choices: `AMOR FNO PCANet`) |
| `--data_path` | `${AMOR_SCRATCH_DATA}/nonlinear_fvar_5_flen_0.2_mvar_1_mlen_0.3_big.npz` |
| `--res_data_template` | `${AMOR_SCRATCH_DATA}/nonlinear_fvar_5_flen_0.2_mvar_1_mlen_0.3_res{res}.npz` |
| `--resolutions` | `50 75 150 200` |
| `--num_samples` | `10000` |
| `--seed` | `42` (default checkpoint names, output names, training seed) |
| `--amor_checkpoint`, `--fno_checkpoint`, `--pcanet_checkpoint` | `${AMOR_SCRATCH_DATA}/nonlinear_model_comparison/fvar_5_flen_0.2_mvar_1_mlen_0.3_{model}_s{seed}_model.pt` |
| `--train_if_missing` | off; when set, a missing checkpoint is trained with `AMOR.training.loop2d.train_model` (hyperparameters of `train_nonlinear_diffusion.py`, batch order from `DATA_SEED`, PCA `random_state=DATA_SEED`) and saved as `--results_dir/fvar_5_flen_0.2_mvar_1_mlen_0.3_{model}_s{seed}_model.pt` |
| `--results_dir` | `${AMOR_SCRATCH_DATA}/mesh_generalization` |
| `--batch_size` | `16` (evaluation) |

## Outputs

One JSON per model, strategy and resolution in `--results_dir`:
`mesh_{model}_{strategy}_res{N}_s{seed}.json` (strategy `native` for the
training grid). Fields: `test_rel_l1_percent`, `test_rel_l2_percent`,
`n_test`, `resolution`, `strategy`, `model`, `checkpoint`, `data_path`,
`test_set`, `split_rule`, `normalization`, `metric`, `seed`.
