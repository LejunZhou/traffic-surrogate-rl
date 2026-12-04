"""Estimate current density from the corrected DeepONet and one detector's earlier readings."""

import hashlib
import json
from pathlib import Path

import numpy as np
from merge_density_study import (
    BAND,
    CHECKPOINT,
    ENSEMBLE,
    OUT,
    CorrectedM15,
    confusion,
    data,
    metrics,
)


def innovations(prior, measured):
    """Features at interval k only see observed minus modeled density through k-1."""
    diff = np.asarray(measured, dtype=np.float64) - prior
    previous = np.pad(diff[:, :-1], ((0, 0), (1, 0)))
    history = []
    for shift in (0, 1, 2, 3, 5, 8, 12, 18):
        lag = np.zeros_like(previous)
        if shift == 0:
            lag = previous
        elif shift < lag.shape[1]:
            lag[:, shift:] = previous[:, :-shift]
        history.extend([lag, np.maximum(lag - 3, 0), np.minimum(lag + 3, 0)])
    return np.stack(history, axis=-1)


class MergeDetectorObserver:
    def __init__(self, model, station, weights):
        self.model = model
        self.station = station
        self.weights = weights

    @classmethod
    def load(
        cls, path=OUT / "observer.npz", checkpoint=CHECKPOINT, ensemble_dir=ENSEMBLE
    ):
        with np.load(path) as z:
            if (
                str(z["prior_sha256"])
                != hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
            ):
                raise ValueError(
                    "Detector observer needs the matching boundary-only correction"
                )
            return cls(
                CorrectedM15.load(checkpoint, ensemble_dir),
                int(z["station"]),
                z["weights"],
            )

    def assimilate(self, density, observed):
        if observed.shape != density[:, self.station].shape:
            raise ValueError("Need one density measurement per episode and interval")
        inputs = innovations(density[:, self.station], observed)
        delta = (inputs @ self.weights).transpose(0, 2, 1)
        return np.maximum(density + delta, 0).astype(np.float32)

    def predict(self, mainline, admitted_ramp, observed):
        density, flow = self.model.predict(mainline, admitted_ramp)
        return self.assimilate(density, observed), flow


def corrected_data(split, model):
    ds = data(split, model.ensemble)
    prior = model.correct_density(ds["d"], ds["r"], ds["rho"])
    return ds, prior


def fit():
    model = CorrectedM15.load(CHECKPOINT, ENSEMBLE)
    tr = [corrected_data(split, model) for split in ("train", "round3", "extra_train")]
    val = [corrected_data(split, model) for split in ("val", "extra_val")]
    y = np.concatenate([ds["y"] for ds, p in tr])
    p = np.concatenate([p for ds, p in tr])
    residual = (y - p).transpose(0, 2, 1).reshape(-1, 19)
    benchmarks = [metrics(p, ds["y"]) for ds, p in val]
    best = 1.0
    selected = (11, np.zeros((24, 19)))
    candidates = []
    for station in (10, 11, 12):
        a = innovations(p[:, station], y[:, station]).reshape(-1, 24)
        cov, rhs = a.T @ a / len(a), a.T @ residual / len(a)
        for penalty in (0.05, 1.0):
            weights = np.linalg.solve(cov + penalty * np.eye(len(cov)), rhs)
            observer = MergeDetectorObserver(model, station, weights)
            scores = [
                metrics(observer.assimilate(prior, ds["y"][:, station]), ds["y"])
                for ds, prior in val
            ]
            qual = all(
                m["field_pct"] <= b["field_pct"] * 1.01
                and m["merge_rmse"] < b["merge_rmse"]
                for m, b in zip(scores, benchmarks)
            )
            score = float(
                np.mean(
                    [
                        m[k] / b[k]
                        for m, b in zip(scores, benchmarks)
                        for k in ("merge_rmse", "hot_rmse")
                    ]
                )
            )
            candidates.append(
                {
                    "station_m": int(model.ensemble.x_grid[station]),
                    "penalty": penalty,
                    "score": score,
                    "qualified": qual,
                    "val": scores[0],
                    "extra_val": scores[1],
                }
            )
            if qual and score < best:
                selected = (station, weights)
                best = score
    station, weights = selected
    np.savez(
        OUT / "observer.npz",
        station=station,
        weights=weights,
        prior_sha256=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
    )
    (OUT / "observer_development.json").write_text(
        json.dumps(candidates, indent=2) + "\n"
    )
    print(
        "Selected detector (m)",
        model.ensemble.x_grid[station],
        "development score",
        best,
    )


def evaluate():
    from merge_density_study import empirical_flags

    observer = MergeDetectorObserver.load()
    results = {}
    rng = np.random.default_rng(126)
    for split in ("test", "policy_test", "policy_ood", "seed_stress"):
        ds, prior = corrected_data(split, observer.model)
        kept = np.arange(19)[BAND]
        kept = kept[kept != observer.station]
        obs = ds["y"][:, observer.station]
        chunks = [
            observer.predict(ds["d"][i : i + 12], ds["r"][i : i + 12], obs[i : i + 12])
            for i in range(0, len(obs), 12)
        ]
        est, q = map(np.concatenate, zip(*chunks))
        np.testing.assert_array_equal(q, ds["qhat"])
        np.testing.assert_array_equal(est, observer.assimilate(prior, obs))
        corrupted = obs.copy()
        corrupted[:, 60:] += 100
        np.testing.assert_array_equal(
            est[:, :, :61], observer.assimilate(prior, corrupted)[:, :, :61]
        )
        result = {
            **metrics(est, ds["y"]),
            **confusion(est, ds["y"]),
            "flow_max_abs_change": 0.0,
        }
        for name, p in (("base", ds["rho"]), ("prior", prior), ("observer", est)):
            es = p[:, kept] - ds["y"][:, kept]
            hot = ds["y"][:, kept] > 30
            result[name + "_other_six_rmse"] = float(np.sqrt((es**2).mean()))
            result[name + "_other_six_hot_rmse"] = float(np.sqrt((es[hot] ** 2).mean()))
        if split != "test":
            profiles = np.unique(ds["profile"])
            draws = rng.integers(len(profiles), size=(10000, len(profiles)))
            rmses = []
            for field in (ds["rho"], prior, est):
                errors = (field[:, BAND].astype(np.float64) - ds["y"][:, BAND]) ** 2
                profile_mse = np.array(
                    [errors[ds["profile"] == pid].mean() for pid in profiles]
                )
                rmses.append(np.sqrt(profile_mse[draws].mean(axis=1)))
            result["paired_profile_intervals"] = {
                name: np.quantile(values - rmses[0], [0.025, 0.975]).tolist()
                for name, values in zip(("boundary", "detector"), rmses[1:])
            }
        result["breakdowns"] = empirical_flags(est).tolist()
        result["peaks"] = est.max(axis=(1, 2)).tolist()
        results[split] = result
        np.save(OUT / f"observer_{split}.npy", est)
    (OUT / "observer_evaluation.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    import argparse

    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "evaluate"])
    torch.set_num_threads(2)
    (fit if parser.parse_args().stage == "fit" else evaluate)()
