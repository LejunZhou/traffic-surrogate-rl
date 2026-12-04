"""Compare queue durations of the locked boundary-only predictors on common SUMO inputs."""

import json

import matplotlib
import numpy as np
import torch
from merge_density_model import CorrectedM15
from merge_density_study import CHECKPOINT, ENSEMBLE
from queue_duration_model import DurationDeepONet, duration_stats, sustained
from queue_duration_rollouts import OUT, REPO
from queue_duration_train import OLD, read_rows

from sumo_env.rollout import breakdown_flags

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SPLITS = ("fresh_blind", "policy_test", "policy_ood", "test", "seed_stress")
COLORS = {"original": "#945224", "control": "#8067a2", "augmented": "#007e78"}


def summarize_records(fields, y, flow, q_true):
    scores = {key: duration_stats(pred, y) for key, pred in fields.items()}
    flow_rel = np.linalg.norm(flow - q_true, axis=1) / np.linalg.norm(q_true, axis=1)
    band = slice(7, 14)
    return {
        "methods": scores,
        "merge_only": {
            k: duration_stats(v[:, band], y[:, band]) for k, v in fields.items()
        },
        "flow_rel_l2_pct": float(flow_rel.mean() * 100),
    }


def paired_interval(masks, truth):
    # Each blind episode is an independent demand profile. Preserve event prevalence for each stratum.
    mins = truth.sum(1) / 2
    jam = mins > 0
    vals = np.stack([np.abs(mask.sum(1) / 2 - mins) for mask in masks])
    rng = np.random.default_rng(671)
    means = []
    for sel in (~jam, jam):
        if sel.any():
            ix = rng.choice(np.flatnonzero(sel), size=(10000, sel.sum()))
            means.append(vals[:, ix].mean(-1))
    result = np.mean(means, axis=0)
    return {
        a: np.quantile(result[2] - result[i], [0.025, 0.975]).tolist()
        for i, a in enumerate(("versus_original", "versus_control"))
    }


def analyze():
    dev = json.loads((OUT / "development.json").read_text())
    augmented = DurationDeepONet.load(
        OUT / "augmented" / dev["augmented"]["evaluated_weights"]
    )
    control = DurationDeepONet.load(
        OUT / "control" / dev["control"]["evaluated_weights"]
    )
    guarded = [
        DurationDeepONet.load(OUT / arm / "calibrated.pt")
        for arm in ("control", "augmented")
    ]
    previous = CorrectedM15.load(CHECKPOINT, ENSEMBLE)
    base = augmented.original
    source_profiles = set(read_rows(OLD + ["fresh_train"], base)[4])
    validation_profiles = set(read_rows(["val", "extra_val", "fresh_dev"], base)[4])
    summaries = {}
    raw = {}
    events = {}
    coverage = {}
    for split in ("fresh_train", "fresh_dev", "fresh_blind"):
        _, y, _, policy, _, _ = read_rows([split], base)
        mask = sustained(y.max(1))
        jam = mask.any(1)
        coverage[split] = {
            "runs": len(y),
            "sustained": int(jam.sum()),
            "policy_runs": int(policy.sum()),
            "policy_sustained": int((policy & jam).sum()),
            "median_positive_min": float(np.median(mask[jam].sum(1) / 2)),
        }
    for split in SPLITS:
        u, y, qt, policy, keys, names = read_rows([split], base, physical=True)
        d, r = u[:, 0], u[:, 1]
        x = base.norm.branch_input(d, r)
        rho0, flow0 = [], []
        for i in range(0, len(x), 12):
            p, q = base.predict_full(x[i : i + 12])
            rho0.append(np.maximum(p.mean(0), 0))
            flow0.append(np.maximum(q.mean(0), 0))
        o = np.concatenate(rho0)
        flow = np.concatenate(flow0)
        p1, q1 = control.predict(d, r)
        p2, q2 = augmented.predict(d, r)
        prior = previous.correct_density(d, r, o)
        for q in (q1, q2):
            np.testing.assert_array_equal(q, flow)
        if split == "fresh_blind":
            assert not (set(keys) & (source_profiles | validation_profiles))
            assert len(set(keys)) == len(y)
            # Perturb all future boundary samples. Verify the user-facing predictor is causal.
            di, ri = d[:3].copy(), r[:3].copy()
            old, oq = augmented.predict(di, ri)
            di[:, 61:] *= 0.5
            ri[:, 61:] *= 0.2
            new, nq = augmented.predict(di, ri)
            np.testing.assert_array_equal(old[:, :, :61], new[:, :, :61])
            np.testing.assert_array_equal(oq[:, :61], nq[:, :61])
        fields = {
            "original": o,
            "previous": prior,
            "raw_control": p1,
            "raw_augmented": p2,
        }
        for name, raw_field, model in zip(("control", "augmented"), (p1, p2), guarded):
            field, qq = model.predict(d, r)
            np.testing.assert_array_equal(qq, flow)
            np.testing.assert_array_equal(
                field,
                model.trained_fraction * raw_field + (1 - model.trained_fraction) * o,
            )
            fields[name] = field
        truth = sustained(y.max(1))
        assert np.array_equal(
            truth.any(1), [breakdown_flags(v, 30, 30)["breakdown"] for v in y]
        )
        masks = {k: sustained(v.max(1)) for k, v in fields.items()}
        subsets = {split: np.ones(len(y), bool)}
        if split == "fresh_blind":
            subsets.update(fresh_policy=policy, fresh_open=~policy)
        for key, idx in subsets.items():
            stats = summarize_records(
                {k: v[idx] for k, v in fields.items()}, y[idx], flow[idx], qt[idx]
            )
            stats["max_flow_change"] = float(np.max(np.abs(q2[idx] - flow[idx])))
            stats["distinct_profiles"] = len({k for k, v in zip(keys, idx) if v})
            stats["train_profile_overlap"] = len(
                source_profiles & {k for k, v in zip(keys, idx) if v}
            )
            if split == "fresh_blind":
                stats["paired_balanced_mae_95"] = paired_interval(
                    [masks[k][idx] for k in ("original", "control", "augmented")],
                    truth[idx],
                )
            summaries[key] = stats
        event_rows = []
        for i, name in enumerate(names):
            row = {"name": name, "policy": bool(policy[i])}
            for key, mask in (("sumo", truth), *masks.items()):
                indices = np.flatnonzero(mask[i])
                row[key] = {
                    "minutes": len(indices) * 0.5,
                    "first_minute": float(indices[0] / 2) if indices.size else None,
                    "overlap_minutes": float((mask[i] & truth[i]).sum() / 2),
                }
            event_rows.append(row)
        events[split] = event_rows
        raw[split] = {
            "sumo": y.max(1),
            **{k: v.max(1) for k, v in fields.items()},
            "policy": policy,
            "names": np.asarray(names),
        }
    result = {"coverage": coverage, "heldout": summaries, "events": events}
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    plot(raw)
    for k, v in summaries.items():
        print(
            k,
            [
                (
                    name,
                    round(m["duration_mae"], 2),
                    round(m["jam_mae"], 2),
                    m["tp"],
                    m["fp"],
                )
                for name, m in v["methods"].items()
            ],
            flush=True,
        )


def plot(raw):
    out = REPO / "_progress/figures/m15_queue_duration"
    out.mkdir(parents=True, exist_ok=True)
    blind = raw["fresh_blind"]
    t = (np.arange(120) + 0.5) / 2
    truth = sustained(blind["sumo"]).sum(1) / 2
    fig, axs = plt.subplots(
        2, 3, figsize=(13.2, 7.4), gridspec_kw={"height_ratios": [1.1, 0.86]}
    )
    fig.subplots_adjust(
        top=0.82, left=0.064, right=0.985, bottom=0.09, wspace=0.27, hspace=0.43
    )
    fig.text(
        0.064,
        0.95,
        "Can boundary inputs recover queue duration?",
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.064,
        0.90,
        "Three-lane SUMO   ·   192 fresh high-load demand profiles   ·   30-second estimates",
        fontsize=11,
    )
    titles = {
        "original": "Original DeepONet",
        "control": "Fine-tuned on earlier data",
        "augmented": "Fine-tuned with new SUMO runs",
    }
    for ax, key in zip(axs[0], titles):
        pred = sustained(blind[key]).sum(1) / 2
        ax.plot([0, 60], [0, 60], ls="--", lw=0.8, color="#838f90")
        ax.scatter(
            truth,
            pred,
            c=COLORS[key],
            s=22,
            alpha=0.49,
            edgecolors="none",
            clip_on=False,
        )
        ax.set(
            xlim=(-1, 61),
            ylim=(-1, 61),
            xlabel="SUMO sustained minutes",
            title=titles[key],
        )
    axs[0, 0].set_ylabel("Predicted sustained minutes")
    ids = np.where(blind["policy"] & (truth > 0))[0]
    typical = ids[np.argmin(np.abs(truth[ids] - np.median(truth[ids])))]
    cases = [
        (blind, typical, "Fresh policy · median positive duration"),
        (
            raw["policy_test"],
            list(raw["policy_test"]["names"]).index("eval_test_p00_test006_s100"),
            "Archived ID · profile 6, seed 100",
        ),
        (
            raw["policy_ood"],
            list(raw["policy_ood"]["names"]).index("eval_ood_p00_ood007_s101"),
            "Archived OOD · profile 7, seed 101",
        ),
    ]
    for ax, (ds, idx, title) in zip(axs[1], cases):
        ax.axhline(30, color="#687274", ls=":", lw=1)
        for key, col, ls in (
            ("sumo", "#26373c", "-"),
            ("original", COLORS["original"], "--"),
            ("augmented", COLORS["augmented"], "-"),
        ):
            ax.plot(t, ds[key][idx], color=col, ls=ls, lw=1.4, label=key)
        ax.set(xlim=(0, 60), ylim=(0, 55), title=title, xlabel="Time (min)")
    axs[1, 0].set_ylabel("Peak density (veh/km/lane)")
    axs[1, 1].legend(
        ["Breakdown threshold", "SUMO", "Original", "With new runs"],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    for ax in axs.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.12)
    fig.savefig(
        out / "queue_duration.png", dpi=155, bbox_inches="tight", pad_inches=0.15
    )
    plt.close(fig)


if __name__ == "__main__":
    torch.set_num_threads(2)
    analyze()
