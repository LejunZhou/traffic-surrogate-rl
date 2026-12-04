"""Density-only correction of the archived seed-0 M15 DeepONet ensemble mean."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


def fingerprint(directory):
    directory = Path(directory)
    paths = [
        "manifest.json",
        *json.loads((directory / "manifest.json").read_text())["members"],
    ]
    return {p: hashlib.sha256((directory / p).read_bytes()).hexdigest() for p in paths}


def features(mainline, ramp, baseline):
    """Build (episode,time,feature) using only boundary values and model outputs through each interval."""
    d, r = np.asarray(mainline, np.float32), np.asarray(ramp, np.float32)
    rho = np.asarray(baseline, np.float32)
    if d.ndim != 2 or r.shape != d.shape or rho.shape != (len(d), 19, d.shape[1]):
        raise ValueError(
            "expected boundary inputs (batch,time) and frozen mean density (batch,19,time)"
        )
    columns = [rho.transpose(0, 2, 1) / 20]

    def add(a):
        columns.append(a[..., None])

    def lag(a, steps):
        idx = np.maximum(np.arange(a.shape[1]) - steps, 0)
        return a[:, idx]

    dlag = lag(
        d, 3
    )  # Lag offered mainline load by three intervals in the queue features.
    for a, scale in ((d, 6000), (r, 2000)):
        for shift in (0, 1, 2, 4, 8, 16):
            add(lag(a, shift) / scale)
        for width in (3, 10, 30):
            totals = np.pad(np.cumsum(a, axis=1, dtype=np.float64), ((0, 0), (1, 0)))
            end = np.arange(1, a.shape[1] + 1)
            start = np.maximum(end - width, 0)
            add((totals[:, end] - totals[:, start]) / (end - start) / scale)
    for a, capacities in (
        (dlag / 3 + r, (2050, 2300, 2550, 2800)),
        (dlag + r, (5000, 5400, 5800, 6200)),
    ):
        for cap in capacities:
            queue = np.zeros_like(a)
            state = np.zeros(len(a), np.float32)
            for k in range(a.shape[1]):
                state = np.maximum(0, 0.97 * state + (a[:, k] - cap) / 120)
                queue[:, k] = state
            add(np.log1p(queue) / 4)
    add(np.broadcast_to(np.arange(d.shape[1], dtype=np.float32) / 120, d.shape))
    return np.concatenate(columns, axis=-1).astype(np.float32)


class DensityReadout(nn.Module):
    def __init__(self, inputs, mean, scale):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        self.layers = nn.Sequential(
            nn.Linear(inputs, 96),
            nn.SiLU(),
            nn.Linear(96, 96),
            nn.SiLU(),
            nn.Linear(96, 19),
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x):
        return self.layers(((x - self.mean) / self.scale).clamp(-10, 10))


class CorrectedM15:
    """Paired density and exit-flow predictions at the original 19 M15 detectors."""

    def __init__(self, ensemble, readout):
        self.ensemble = ensemble
        self.readout = readout.eval()

    @classmethod
    def load(cls, checkpoint, ensemble_dir):
        from surrogate.deeponet import DeepONetEnsemble

        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if ck["ensemble_sha256"] != fingerprint(ensemble_dir):
            raise ValueError("The correction needs the matching M15 ensemble")
        s = ck["state"]
        readout = DensityReadout(len(s["mean"]), s["mean"], s["scale"])
        readout.load_state_dict(s)
        return cls(DeepONetEnsemble.load(ensemble_dir, device="cpu"), readout)

    @torch.inference_mode()
    def correct_density(self, mainline, ramp, rho):
        correction = self.readout(
            torch.from_numpy(features(mainline, ramp, rho))
        ).numpy()
        return np.maximum(rho + correction.transpose(0, 2, 1), 0)

    @torch.inference_mode()
    def predict(self, mainline, admitted_ramp):
        """Physical units; inputs (batch,120), outputs (batch,19,120) and (batch,120)."""
        x = self.ensemble.norm.branch_input(mainline, admitted_ramp)
        rho, q = self.ensemble.predict_full(x)
        rho = np.maximum(rho.mean(axis=0), 0)
        return self.correct_density(mainline, admitted_ramp, rho), np.maximum(
            q.mean(axis=0), 0
        )
