"""Boundary-only DeepONet with independently trained density and original exit-flow paths."""

import copy
from pathlib import Path

import numpy as np
import torch
from merge_density_model import fingerprint
from merge_density_study import ENSEMBLE

from surrogate.deeponet import DeepONetEnsemble


class DurationDeepONet:
    def __init__(self, original, density, trained_fraction):
        self.original = original
        self.density = density
        self.trained_fraction = trained_fraction

    @classmethod
    def load(cls, checkpoint, ensemble_dir=ENSEMBLE):
        pack = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if pack["source"] != fingerprint(ensemble_dir):
            raise ValueError("Archive weights do not match the recorded M15 source")
        base = DeepONetEnsemble.load(ensemble_dir, device="cpu")
        models = [copy.deepcopy(m) for m in base.members]
        for model, weights in zip(models, pack["members"], strict=True):
            model.load_state_dict(weights)
        density = DeepONetEnsemble(
            models, base.norm, base.config, base.x_grid, base.L, base.T, base.dt
        )
        return cls(base, density, pack.get("trained_fraction", 1.0))

    def predict(self, mainline, admitted_ramp):
        """Use physical units and two arrays of shape (episodes, 120)."""
        x = self.original.norm.branch_input(mainline, admitted_ramp)
        if x.ndim != 3 or x.shape[1:] != (2, self.original.K):
            raise ValueError(
                "Expected complete hourly trajectories with 120 boundary intervals"
            )
        densities, flows = [], []
        for i in range(0, len(x), 12):
            density, _ = self.density.predict_full(x[i : i + 12])
            original_rho, flow = self.original.predict_full(x[i : i + 12])
            densities.append(
                self.trained_fraction * np.maximum(0, density.mean(0))
                + (1 - self.trained_fraction) * np.maximum(0, original_rho.mean(0))
            )
            flows.append(np.maximum(0, flow.mean(0)))
        return np.concatenate(densities), np.concatenate(flows)


def sustained(peak):
    """True at every interval belonging to an uninterrupted run of ten or more."""
    spans = np.lib.stride_tricks.sliding_window_view(peak > 30, 10, axis=-1).all(-1)
    padded = np.pad(spans, [(0, 0)] * (spans.ndim - 1) + [(9, 9)])
    return np.lib.stride_tricks.sliding_window_view(padded, 10, axis=-1).any(-1)


def duration_stats(pred, truth):
    pred_mask, actual = sustained(pred.max(1)), sustained(truth.max(1))
    tp = pred_mask.any(1) & actual.any(1)
    pos, neg = actual.any(1), ~actual.any(1)
    pred_min, true_min = pred_mask.sum(1) * 0.5, actual.sum(1) * 0.5
    err = pred_min - true_min
    overlap = (actual & pred_mask).sum(1)
    union = (actual | pred_mask).sum(1)

    def avg(v):
        return float(v.mean()) if len(v) else None

    def longest(mask):
        indices = np.arange(mask.shape[1])
        last_clear = np.maximum.accumulate(np.where(mask, -1, indices), axis=1)
        return (indices - last_clear).max(axis=1) * 0.5

    fp = int((neg & pred_mask.any(1)).sum())
    return {
        "n": len(pred),
        "positives": int(pos.sum()),
        "tp": int(tp.sum()),
        "fp": fp,
        "fn": int((pos & ~tp).sum()),
        "false_positive_rate": fp / max(neg.sum(), 1),
        "duration_mae": avg(abs(err)),
        "jam_mae": avg(abs(err[pos])),
        "clear_mae": avg(abs(err[neg])),
        "true_jam_mean": avg(true_min[pos]),
        "pred_jam_mean": avg(pred_min[pos]),
        "jam_iou": avg(overlap[pos] / union[pos]),
        "timed_hits": int((tp & (overlap > 0)).sum()),
        "longest_spell_mae_on_jams": avg(
            abs(longest(pred_mask)[pos] - longest(actual)[pos])
        ),
        "onset_mae_overlapping_events": avg(
            0.5 * abs(pred_mask.argmax(1)[overlap > 0] - actual.argmax(1)[overlap > 0])
        ),
        "field_l2_pct": 100
        * avg(np.sqrt(((pred - truth) ** 2).sum((1, 2)) / (truth**2).sum((1, 2)))),
    }


def write_model(path, members, trained_fraction=1.0):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "source": fingerprint(ENSEMBLE),
            "members": members,
            "trained_fraction": trained_fraction,
        },
        tmp,
    )
    tmp.replace(path)
