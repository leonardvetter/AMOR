"""Wall-clock protocol for comparable train and inference times.

Training time per epoch is the mean wall-clock time of epochs 2 through 6 of
the training pass only (no validation or metric passes; all epochs if fewer
than 6 ran, epoch 1 excluded when at least 2 ran). Inference time is the median
batch time over 100 batches after 20 warm-up batches, divided by the batch
size; the batches already sit on the device. Trainers time their own training
loop with ``EpochClock`` and call ``time_inference`` after training. With
``AMOR_PROTOCOL_OUT`` set, ``maybe_run`` runs a stand-alone 6-epoch protocol
instead of training.
"""
from __future__ import annotations

import json
import os
import socket
import time
from pathlib import Path

import numpy as np
import torch

N_WARMUP = 20
N_TIMED = 100
FIRST_EPOCH = 2
LAST_EPOCH = 6


def _sync(device) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def _default_forward(model, batch):
    return model(batch[0])


class EpochClock:
    """Times the training pass of each epoch with device synchronization."""

    def __init__(self, device):
        self.device = device
        self.times: list[float] = []
        self._t0 = None

    def start(self) -> None:
        _sync(self.device)
        self._t0 = time.perf_counter()

    def stop(self) -> float:
        _sync(self.device)
        dt = time.perf_counter() - self._t0
        self.times.append(dt)
        return dt


def train_seconds_per_epoch(epoch_times) -> float:
    times = [float(t) for t in epoch_times]
    if not times:
        return float("nan")
    window = times[FIRST_EPOCH - 1:LAST_EPOCH] if len(times) >= FIRST_EPOCH else times
    return float(np.mean(window))


@torch.no_grad()
def time_inference(model, loader, device, forward=None) -> dict:
    """Median forward time per sample over ``N_TIMED`` resident batches.

    ``forward(model, batch)`` receives the loader batch (tuple of tensors on
    ``device``); the default evaluates ``model(batch[0])``.
    """
    forward = forward or _default_forward
    model.eval()
    resident = []
    for i, batch in enumerate(loader):
        if i >= N_WARMUP + N_TIMED:
            break
        resident.append(tuple(t.to(device) for t in batch))
    if not resident:
        raise RuntimeError("inference loader was empty")
    for i in range(N_WARMUP):
        forward(model, resident[i % len(resident)])
    _sync(device)
    samples = []
    for i in range(N_TIMED):
        batch = resident[(N_WARMUP + i) % len(resident)]
        _sync(device)
        t0 = time.perf_counter()
        forward(model, batch)
        _sync(device)
        samples.append(time.perf_counter() - t0)
    med = float(np.median(samples))
    bs = int(resident[0][0].shape[0])
    return {
        "inference_ms_per_sample": med / bs * 1000.0,
        "inference_batch_s_median": med,
        "inference_batch_size": bs,
        "inference_resident_batches": len(resident),
    }


def timing_record(epoch_times, inference: dict) -> dict:
    """Timing fields written by every trainer."""
    return {
        "train_sec_per_epoch": train_seconds_per_epoch(epoch_times),
        "train_epoch_s": [float(t) for t in epoch_times],
        "timing_protocol": (
            f"train: mean of epochs {FIRST_EPOCH}-{LAST_EPOCH}, training pass only; "
            f"inference: median of {N_TIMED} batches after {N_WARMUP} warm-up, per sample"
        ),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        **inference,
    }


def protocol_requested() -> bool:
    return bool(os.environ.get("AMOR_PROTOCOL_OUT"))


def maybe_run(model, loader, device, loss_fn, meta) -> bool:
    """Run the timing protocol and return True when this process should stop."""
    if not protocol_requested():
        return False
    entry = meta["entry"]
    out = Path(os.environ["AMOR_PROTOCOL_OUT"]) / f"{entry}.json"
    run_protocol(model, loader, device, loss_fn, out, meta)
    return True


def run_protocol(model, loader, device, loss_fn, out_path, meta, lr=2e-3, weight_decay=1e-4,
                 forward=None):
    """``LAST_EPOCH`` training epochs, then ``time_inference`` on the same loader."""
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    clock = EpochClock(device)
    for ep in range(1, LAST_EPOCH + 1):
        model.train()
        clock.start()
        n_batches = 0
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model, xb, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            n_batches += 1
        dt = clock.stop()
        print(f"protocol epoch {ep}/{LAST_EPOCH} {dt:.3f}s batches={n_batches}", flush=True)

    record = {
        **meta,
        **timing_record(clock.times, time_inference(model, loader, device, forward)),
        "node": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cpus": os.environ.get("SLURM_CPUS_PER_TASK") or str(os.cpu_count()),
    }
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2))
    print(
        f"wrote {path} train_s={record['train_sec_per_epoch']:.3f} "
        f"infer_ms={record['inference_ms_per_sample']:.4f} gpu={record['gpu']}",
        flush=True,
    )
    return record
