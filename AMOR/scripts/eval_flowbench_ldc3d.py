#!/usr/bin/env python3
"""Re-evaluate FlowBench 3D LDC checkpoints written by train_flowbench_ldc3d_single.py.

Each run is identified by its ``{file_stem}_results.json``. The evaluation uses
the run's geometry split (``split_seed``), the train-split normalization file
``ldc3d_split{split_seed}.norm.npz``, and, for AMOR, the basis file recorded in
the results (``basis_file``), from which the basis buffers dropped from the
checkpoint are rebuilt. Reports denormalized train/test relative L1/L2, the
training time per epoch recorded by the trainer, and the inference time of
``AMOR.training.protocol_timing``. Writes ``{file_stem}_eval.json`` per run and
``ldc3d_eval.json`` for all evaluated runs.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from AMOR.models.PCAReducerVolume import PCAReducerVolume
from AMOR.data.flowbench3d import (
    DEFAULT_DATA_DIR,
    DEFAULT_RESULTS_DIR,
    default_cache_dir,
    geometry_ids,
    geometry_split,
    make_dataloaders,
    open_flowbench_mmap,
)
from AMOR.training.loop3d import filter_checkpoint_state
from AMOR.training.metrics3d import eval_split
from AMOR.training.protocol_timing import time_inference
from AMOR.training.torch_utils import strip_compile_prefix
from train_flowbench_ldc3d_single import HYPERPARAMETERS, build_model, relative_field_errors


def load_run(results_path: str) -> dict:
    with open(results_path) as f:
        saved = json.load(f)
    hyperparams = dict(HYPERPARAMETERS)
    hyperparams.update(saved.get("hyperparameters", {}))
    for key in ("k_in", "k_out"):
        if key in saved:
            hyperparams[key] = saved[key]
    stem = saved.get("file_stem") or os.path.basename(results_path).removesuffix("_results.json")
    return {"saved": saved, "hyperparams": hyperparams, "stem": stem}


def load_checkpoint(model, ckpt_path: str, device: torch.device, model_name: str) -> None:
    """Load weights; AMOR checkpoints omit the fitted basis buffers rebuilt from the basis file."""
    state = strip_compile_prefix(torch.load(ckpt_path, map_location=device, weights_only=True))
    if model_name != "AMOR":
        model.load_state_dict(state)
        return
    missing, unexpected = model.load_state_dict(state, strict=False)
    expected_missing = set(model.state_dict()) - set(filter_checkpoint_state(model.state_dict()))
    bad_missing = [k for k in missing if k not in expected_missing]
    if unexpected or bad_missing:
        raise RuntimeError(
            f"checkpoint/model mismatch: unexpected={unexpected[:8]} missing={bad_missing[:8]}"
        )


def eval_one(results_path: str, results_dir: str, data_dir: str, cache_dir: str | None, device):
    run = load_run(results_path)
    saved, hyperparams, stem = run["saved"], run["hyperparams"], run["stem"]
    model_name = saved["model"]
    ckpt = saved.get("checkpoint") or os.path.join(results_dir, f"{stem}_model.pt")
    if not os.path.exists(ckpt):
        raise FileNotFoundError(ckpt)
    split_seed = int(hyperparams["split_seed"])

    norm_path = os.path.join(results_dir, f"ldc3d_split{split_seed}.norm.npz")
    norm_npz = np.load(norm_path)
    norm = (norm_npz["x_mean"], norm_npz["x_std"], norm_npz["y_mean"], norm_npz["y_std"])
    y_mean = torch.from_numpy(norm[2].astype(np.float32))
    y_std = torch.from_numpy(norm[3].astype(np.float32))

    cache_dir = cache_dir or str(default_cache_dir(data_dir))
    x_mmap, y_mmap = open_flowbench_mmap(data_dir, cache_dir)
    split = geometry_split(
        geometry_ids(x_mmap, cache_dir),
        train_frac=hyperparams["train_frac"],
        val_frac=hyperparams["val_frac"],
        seed=split_seed,
    )
    loaders = make_dataloaders(x_mmap, y_mmap, split, norm, batch_size=1, num_workers=0)

    rb = None
    if model_name == "AMOR":
        basis_file = saved.get("basis_file")
        if not basis_file or not os.path.exists(basis_file):
            raise FileNotFoundError(f"basis file of {stem} not found: {basis_file}")
        rb = PCAReducerVolume.load(basis_file)
        rb.truncate(int(hyperparams["k_in"]), int(hyperparams["k_out"]))
    out = build_model(model_name, x_mmap, rb, hyperparams)
    model = out[0] if model_name == "AMOR" else out
    load_checkpoint(model, ckpt, device, model_name)
    model.to(device).eval()

    train_l1, train_l2 = eval_split(model, loaders["train"], device, y_mean, y_std, relative_field_errors)
    test_l1, test_l2 = eval_split(model, loaders["test"], device, y_mean, y_std, relative_field_errors)
    infer = time_inference(model, loaders["test"], device)

    return stem, {
        "model": model_name,
        "file_stem": stem,
        "checkpoint": ckpt,
        "basis_file": saved.get("basis_file"),
        "seed": int(hyperparams["seed"]),
        "split_seed": split_seed,
        "k_in": hyperparams.get("k_in"),
        "k_out": hyperparams.get("k_out"),
        "train_rel_l1": train_l1,
        "train_rel_l2": train_l2,
        "test_rel_l1": test_l1,
        "test_rel_l2": test_l2,
        "train_sec_per_epoch": saved.get("train_sec_per_epoch"),
        **infer,
    }


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--results-json", nargs="*", default=None,
                   help="trainer *_results.json files to evaluate (default: all in --results-dir)")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = args.results_json or sorted(glob.glob(os.path.join(args.results_dir, "ldc3d_*_results.json")))
    if not paths:
        raise SystemExit(f"No ldc3d_*_results.json in {args.results_dir}")

    reports = []
    for path in paths:
        print(f"=== {os.path.basename(path)} ===", flush=True)
        stem, report = eval_one(path, args.results_dir, args.data_dir, args.cache_dir, device)
        reports.append(report)
        with open(os.path.join(args.results_dir, f"{stem}_eval.json"), "w") as f:
            json.dump(report, f, indent=2)

    out_path = os.path.join(args.results_dir, "ldc3d_eval.json")
    with open(out_path, "w") as f:
        json.dump(reports, f, indent=2)
    print(json.dumps(reports, indent=2))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
