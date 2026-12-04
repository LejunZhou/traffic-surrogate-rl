"""Fit and evaluate the density correction using only development results for selection."""

import argparse
import hashlib
import json
import sys

import numpy as np
import torch
from merge_density_model import CorrectedM15, DensityReadout, features, fingerprint
from merge_density_rollouts import OUT, ROOT

sys.path.insert(0, str(ROOT / "src"))
from sumo_env.rollout import breakdown_flags
from surrogate.deeponet import DeepONetEnsemble

RUN = ROOT / "runs/aggregation/deeponet_s0"
ENSEMBLE = RUN / "ensemble_r3"
CHECKPOINT = OUT / "selected.pt"
BAND = slice(7, 14)  # 800 through 1400 m, inclusive
EXPECTED = {
    "train": 482,
    "round3": 54,
    "val": 103,
    "test": 107,
    "extra_train": 144,
    "extra_val": 48,
    "policy_test": 90,
    "policy_ood": 36,
    "seed_stress": 60,
}


def sources(split):
    if split in {"train", "val", "test"}:
        folder = ROOT / "data/round0"
        paths = [
            folder / f
            for f in json.loads((folder / "split_index.json").read_text())[split]
        ]
    else:
        folder = RUN / "rollouts_r3" if split == "round3" else OUT / split
        paths = sorted(folder.glob("*.npz"))
    if len(paths) != EXPECTED[split]:
        raise RuntimeError(
            f"{split}: found {len(paths)} of {EXPECTED[split]} expected rollouts"
        )
    return paths


def data(split, model):
    cache = OUT / f"pred_{split}.npz"
    paths = sources(split)
    signature = hashlib.sha256(
        json.dumps(fingerprint(ENSEMBLE), sort_keys=True).encode()
    )
    for path in paths:
        signature.update(path.name.encode())
        signature.update(hashlib.sha256(path.read_bytes()).digest())
    cache_key = signature.hexdigest()
    if cache.exists():
        with np.load(cache) as z:
            if "cache_key" in z and str(z["cache_key"]) == cache_key:
                return {k: z[k] for k in z.files if k != "cache_key"}
    items = []
    for path in paths:
        with np.load(path) as z:
            assert np.array_equal(z["x_grid"], model.x_grid)
            p = json.loads(str(z["meta"]))
            items.append(
                (
                    z["mainline_demand"],
                    z["ramp_inflow_vph"],
                    z["density"],
                    z["outflow_vph"],
                    p["profile"]["index"],
                    p["sumo_seed"],
                    path.stem,
                )
            )
    d, r, y, q, profile, seed, name = map(np.stack, zip(*items))
    rho, qhat, peaks = [], [], []
    for start in range(0, len(d), 12):
        sl = slice(start, start + 12)
        pr, pq = model.predict_full(model.norm.branch_input(d[sl], r[sl]))
        rho.append(np.maximum(pr.mean(axis=0), 0))
        qhat.append(np.maximum(pq.mean(axis=0), 0))
        peaks.append(pr.max(axis=(2, 3)).T)
    ds = {
        "d": d,
        "r": r,
        "y": y,
        "q": q,
        "profile": profile,
        "seed": seed,
        "name": name,
        "rho": np.concatenate(rho),
        "qhat": np.concatenate(qhat),
        "peaks": np.concatenate(peaks),
    }
    np.savez(cache, cache_key=cache_key, **ds)
    return ds


def rel_l2(pred, y):
    axes = tuple(range(1, y.ndim))
    return np.sqrt(((pred - y) ** 2).sum(axis=axes) / (y**2).sum(axis=axes))


def metrics(pred, y):
    diff = pred[:, BAND] - y[:, BAND]
    hot = y[:, BAND] > 30
    return {
        "field_pct": float(100 * rel_l2(pred, y).mean()),
        "merge_rmse": float(np.sqrt(np.mean(diff**2))),
        "hot_rmse": float(np.sqrt(np.mean(diff[hot] ** 2))),
        "hot_bias": float(diff[hot].mean()),
        "free_rmse": float(np.sqrt(np.mean(diff[~hot] ** 2))),
    }


def empirical_flags(fields):
    return np.array([breakdown_flags(f, 30, 30)["breakdown"] for f in fields])


def coverage(ds):
    y = ds["y"]
    active = (y > 25) & (np.arange(19)[None, :, None] < 14)
    return {
        "episodes": len(y),
        "breakdowns": int(empirical_flags(y).sum()),
        "hot_cells": int((y > 30).sum()),
        "all_cells": y.size,
        "hot_fraction": float((y > 30).mean()),
        "weighted_band_fraction": float(3 * active.sum() / (y.size + 2 * active.sum())),
    }


def train(base):
    trainsets = [data(k, base) for k in ("train", "round3", "extra_train")]
    vals = [data(k, base) for k in ("val", "extra_val")]
    bv = [metrics(v["rho"], v["y"]) for v in vals]
    xs = [features(ds["d"], ds["r"], ds["rho"]) for ds in trainsets]
    vx = [torch.from_numpy(features(v["d"], v["r"], v["rho"])) for v in vals]
    log = []
    best = 1.0
    # Identity is the fallback when no candidate passes both whole-field and merge checks.
    chosen = DensityReadout(
        xs[0].shape[-1], np.zeros(xs[0].shape[-1]), np.ones(xs[0].shape[-1])
    ).state_dict()
    selection = {"training": "identity", "hot_weight": 1, "epoch": 0, "score": 1.0}
    for augment in (False, True):
        keep = 3 if augment else 2
        x = torch.from_numpy(np.concatenate(xs[:keep]).reshape(-1, xs[0].shape[-1]))
        y = torch.from_numpy(
            np.concatenate(
                [s["y"].transpose(0, 2, 1) for s in trainsets[:keep]]
            ).reshape(-1, 19)
        )
        residual = y - torch.from_numpy(
            np.concatenate(
                [s["rho"].transpose(0, 2, 1) for s in trainsets[:keep]]
            ).reshape(-1, 19)
        )
        for weight in (1, 3, 8):
            torch.manual_seed(1202)
            net = DensityReadout(x.shape[1], x.mean(0), x.std(0).clamp_min(0.02))
            opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.001)
            weights = torch.ones_like(y)
            weights[:, BAND] += (weight - 1) * (y[:, BAND] > 30)
            for epoch in range(1, 33):
                for batch in torch.randperm(len(x)).split(768):
                    err = (net(x[batch]) - residual[batch]) ** 2
                    loss = (err * weights[batch]).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                if epoch not in (4, 8, 16, 24, 32):
                    continue
                with torch.inference_mode():
                    vals_m = [
                        metrics(
                            np.maximum(v["rho"] + net(f).numpy().transpose(0, 2, 1), 0),
                            v["y"],
                        )
                        for v, f in zip(vals, vx)
                    ]
                qual = all(
                    m["field_pct"] <= b["field_pct"] * 1.01
                    and m["merge_rmse"] < b["merge_rmse"]
                    for m, b in zip(vals_m, bv)
                )
                score = float(
                    np.mean(
                        [
                            m[k] / b[k]
                            for m, b in zip(vals_m, bv)
                            for k in ("merge_rmse", "hot_rmse")
                        ]
                    )
                )
                row = {
                    "augmented": augment,
                    "hot_weight": weight,
                    "epoch": epoch,
                    "score": score,
                    "qualified": qual,
                    "val": vals_m[0],
                    "extra_val": vals_m[1],
                }
                log.append(row)
                if qual and score < best:
                    best, selection = score, row
                    chosen = {k: v.clone() for k, v in net.state_dict().items()}
            print(
                "Fit augmented",
                augment,
                "hot weight",
                weight,
                "best eligible score",
                round(best, 4),
                flush=True,
            )
    provenance = fingerprint(ENSEMBLE)
    torch.save({"state": chosen, "ensemble_sha256": provenance}, CHECKPOINT)
    result = {
        "selection": selection,
        "candidates": log,
        "baseline_val": bv,
        "source_sha256": provenance,
        "coverage": {
            k: coverage(v)
            for k, v in zip(
                ("train", "round3", "extra_train", "val", "extra_val"), trainsets + vals
            )
        },
    }
    (OUT / "development.json").write_text(json.dumps(result, indent=2) + "\n")


def confusion(pred, y):
    truth, estimate = empirical_flags(y), empirical_flags(pred)
    return {
        "tp": int((truth & estimate).sum()),
        "fp": int((~truth & estimate).sum()),
        "fn": int((truth & ~estimate).sum()),
        "tn": int((~truth & ~estimate).sum()),
    }


def seed_variation(ds):
    # At each interval, compare only seeds whose full two-channel forcing prefix is identical.
    y, d, r = ds["y"], ds["d"], ds["r"]
    gaps, peak_gaps, opposite = [], [], []
    n_pairs = 0
    all_pairs = 0
    discordant_profiles = set()
    for profile in np.unique(ds["profile"]):
        ix = np.where(ds["profile"] == profile)[0]
        for j, i in enumerate(ix):
            for other in ix[:j]:
                all_pairs += 1
                different = np.flatnonzero((d[i] != d[other]) | (r[i] != r[other]))
                end = int(different[0]) if len(different) else d.shape[1]
                if end:
                    gaps.extend(
                        np.abs(y[i, BAND, :end] - y[other, BAND, :end])
                        .flatten()
                        .tolist()
                    )
                if end == d.shape[1]:
                    n_pairs += 1
                    peak_gaps.append(float(abs(y[i].max() - y[other].max())))
                    opposite.append(empirical_flags(y[[i, other]]).sum() == 1)
                    if opposite[-1]:
                        discordant_profiles.add(int(profile))
    return {
        "profiles": len(np.unique(ds["profile"])),
        "pairs": all_pairs,
        "identical_full_pairs": n_pairs,
        "discordant_profiles": sorted(discordant_profiles),
        "matched_prefix_cell_pairs": len(gaps),
        "max_matched_cell_gap": float(max(gaps)) if gaps else None,
        "full_pair_discordant_breakdowns": int(np.sum(opposite)),
        "max_full_pair_peak_gap": max(peak_gaps, default=None),
    }


def evaluate(base):
    corrected = CorrectedM15.load(CHECKPOINT, ENSEMBLE)
    results = {}
    for split in ("test", "policy_test", "policy_ood", "seed_stress"):
        ds = data(split, base)
        preds, flows = [], []
        for start in range(0, len(ds["d"]), 12):
            sl = slice(start, start + 12)
            p, q = corrected.predict(ds["d"][sl], ds["r"][sl])
            preds.append(p)
            flows.append(q)
        p = np.concatenate(preds)
        q = np.concatenate(flows)
        np.testing.assert_array_equal(q, ds["qhat"])
        result = {
            "n": len(p),
            "q_pct": 100 * float(rel_l2(q, ds["q"]).mean()),
            "q_max_abs_change": float(np.max(abs(q - ds["qhat"]))),
        }
        for k, arr in (("original", ds["rho"]), ("corrected", p)):
            result[k] = {**metrics(arr, ds["y"]), **confusion(arr, ds["y"])}
        print(split, result, flush=True)
        if split == "seed_stress":
            result["paired_forcing"] = seed_variation(ds)
        cases = []
        for i in range(len(p)):
            cases.append(
                {
                    "profile": int(ds["profile"][i]),
                    "seed": int(ds["seed"][i]),
                    "true_peak": float(ds["y"][i].max()),
                    "base_peak": float(ds["rho"][i].max()),
                    "corrected_peak": float(p[i].max()),
                    "member_peaks": ds["peaks"][i].tolist(),
                    "true": breakdown_flags(ds["y"][i], 30, 30),
                    "original": breakdown_flags(ds["rho"][i], 30, 30),
                    "corrected": breakdown_flags(p[i], 30, 30),
                }
            )
        result["episodes"] = cases
        results[split] = result
        np.save(OUT / f"corrected_{split}.npy", p)
    (OUT / "evaluation.json").write_text(json.dumps(results, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "evaluate"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    base = DeepONetEnsemble.load(ENSEMBLE, device="cpu")
    assert len(base.x_grid) == 19 and base.dt == 30 and base.K == 120
    (train if args.stage == "train" else evaluate)(base)


if __name__ == "__main__":
    main()
