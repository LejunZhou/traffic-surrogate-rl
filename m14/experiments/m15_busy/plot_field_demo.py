"""Reproduce the ACC field-comparison panels on frozen three-lane M15 traffic."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

COLORS = {
    "main": "#2063A5",
    "arrivals": "#D09811",
    "meter": "#D35C35",
    "truth": "#202629",
    "model": "#00866F",
}
REPO = Path(__file__).resolve().parents[3]


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cases_and_config(root, seed):
    from audit import verified_request

    cases = []
    shared_env = None
    for split in ("test", "ood"):
        path = root / f"runs/study/deeponet/eval/A1_s{seed}_{split}.jsonl"
        frozen = root / f"configs/profiles/{split}.json"
        assert sha(frozen) == read(root / "frozen_profiles.json")[frozen.name]
        profiles = read(frozen)["profiles"]
        req = verified_request(path, {(p["set"], p["index"]): p for p in profiles})
        env = {k: v for k, v in req["environment"].items() if k != "network_dir"}
        assert shared_env is None or shared_env == env
        shared_env = env
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(rows) == (90 if split == "test" else 36)
        selected = []
        if split == "test":
            median = np.median([r["tts_veh_h"] for r in rows])
            typical = min(
                rows, key=lambda r: (abs(r["tts_veh_h"] - median), r["profile_index"], r["sumo_seed"])
            )
            selected.append(("Typical ID", typical))
        jams = [r for r in rows if r["breakdown"]]
        congested = min(jams, key=lambda r: (-r["jam_steps"], r["profile_index"], r["sumo_seed"]))
        selected.append(("Congested ID" if split == "test" else "Congested OOD", congested))
        for label, row in selected:
            (job,) = (
                j
                for j in req["jobs"]
                if j["profile"]["index"] == row["profile_index"] and j["sumo_seed"] == row["sumo_seed"]
            )
            assert sha(Path(job["policy"])) == req["dependencies"][job["policy"]]
            cases.append((label, row, {**job, "out_dir": None, "return_arrays": True}))
    return cases, shared_env


def relative_l2(estimate, truth):
    return float(np.linalg.norm(estimate - truth) / np.linalg.norm(truth))


def replay(root):
    from sumo_env.parallel_rollouts import run_jobs
    from sumo_env.rollout import breakdown_flags
    from surrogate.deeponet import DeepONetEnsemble

    seed = 0
    cases, env = cases_and_config(root, seed)
    run = root / f"runs/aggregation/deeponet_s{seed}"
    selected_round = read(run / "study.json")["A1_round"]
    (stage,) = (r for r in read(run / "rounds.json") if r["round"] == selected_round)
    assert sha(run / "A1_final.zip") == sha(Path(stage["selected_path"]))
    model_dir = Path(stage["ensemble_before"])
    ens = DeepONetEnsemble.load(model_dir, device="cpu")
    assert (ens.M, len(ens.x_grid), ens.K) == (5, 19, 120)
    with tempfile.TemporaryDirectory() as tmp:
        results = run_jobs(
            [j for _, _, j in cases],
            {**env, "sumo_backend": "libsumo"},
            workers=2,
            network_root=str(Path(tmp) / "replay"),
            progress=False,
        )
    series = []
    for (label, row, job), result in zip(cases, results, strict=True):
        assert result["name"] == job["name"]
        arrays, metrics = result["arrays"], result["metrics"]
        for key in ("tts_veh_h", "return", "rho_max", "jam_steps", "served_veh", "mean_action"):
            np.testing.assert_allclose(metrics[key], row[key], rtol=0, atol=1e-5)
        assert int(arrays["num_mainline_lanes"]) == 3 and metrics["teleports"] == 0
        u = ens.norm.branch_input(arrays["mainline_demand"], arrays["ramp_inflow_vph"])[None]
        with torch.inference_mode():
            density, flow = ens.predict_full(u)
        rho_hat = np.maximum(density[:, 0].mean(axis=0), 0)
        q_hat = np.maximum(flow[:, 0].mean(axis=0), 0)
        assert rho_hat.shape == arrays["density"].shape == (19, 120)
        assert q_hat.shape == arrays["outflow_vph"].shape == (120,)
        assert np.isfinite(rho_hat).all() and np.isfinite(q_hat).all()
        predicted = breakdown_flags(rho_hat, ens.dt, threshold=row["breakdown_density_veh_km"])
        record = {
            "label": label,
            "profile": row["profile_index"],
            "traffic_seed": row["sumo_seed"],
            "mainline_family": job["profile"]["params"]["mainline"]["family"],
            "density_l2": relative_l2(rho_hat, arrays["density"]),
            "flow_l2": relative_l2(q_hat, arrays["outflow_vph"]),
            "true_peak": row["rho_max"],
            "predicted_peak": float(rho_hat.max()),
            "true_jam_intervals": row["jam_steps"],
            "predicted_jam_intervals": predicted["jam_steps"],
            "true_onset_min": row["breakdown_onset_min"],
            "predicted_onset_min": predicted["breakdown_onset_min"],
            "tts_veh_h": row["tts_veh_h"],
        }
        series.append((record, arrays, rho_hat, q_hat))
    merge = read(model_dir / "manifest.json")["geometry"]["ramp_position_m"]
    return series, np.asarray(ens.x_grid), ens.dt, merge, model_dir


def draw(series, stations, dt, merge, out):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.6,
            "axes.labelsize": 10.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#899598",
            "xtick.color": "#465153",
            "ytick.color": "#465153",
            "text.color": "#192627",
            "pdf.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(15.2, 9.1), facecolor="white")
    grid = fig.add_gridspec(
        6,
        4,
        width_ratios=(1.05, 1.19, 1.19, 1.10),
        height_ratios=(0.16, 1, 0.16, 1, 0.16, 1),
        left=0.060,
        right=0.978,
        top=0.844,
        bottom=0.112,
        wspace=0.30,
        hspace=0.31,
    )
    fig.text(
        0.060, 0.967, "Three-lane freeway  |  SUMO and DeepONet", fontsize=22, weight="bold", va="center"
    )
    handles = [Line2D([], [], color=COLORS[k], lw=2, ls="--" if k == "arrivals" else "-") for k in COLORS]
    fig.legend(
        handles,
        ["Mainline demand", "Ramp arrivals", "Metered ramp inflow", "SUMO exit flow", "DeepONet exit flow"],
        loc="center left",
        bbox_to_anchor=(0.055, 0.921),
        ncol=5,
        frameon=False,
        columnspacing=2.25,
        handlelength=2.2,
    )
    headings = ("Traffic inputs", "SUMO density", "DeepONet density", "Downstream exit flow")
    for col, title in enumerate(headings):
        fig.text(grid[0, col].get_position(fig).x0, 0.878, title, fontsize=13.2, weight="bold")
    dmax = max(max(float(v[1]["density"].max()), float(v[2].max())) for v in series)
    vmax = 5 * np.ceil(dmax / 5)
    fmax = max(
        np.max([a["mainline_demand"], a["ramp_inflow_vph"], a["ramp_arrival"], a["outflow_vph"], q])
        for _, a, _, q in series
    )
    flow_limit = 1000 * np.ceil(fmax / 1000)
    edges = np.arange(series[0][1]["density"].shape[1] + 1) * dt / 60
    mid = (edges[:-1] + edges[1:]) / 2
    half_dx = (stations[1] - stations[0]) / 2
    extent = (edges[0], edges[-1], (stations[0] - half_dx) / 1000, (stations[-1] + half_dx) / 1000)
    last = len(series) - 1
    for i, (rec, a, rho, q) in enumerate(series):
        band = fig.add_subplot(grid[2 * i, :])
        band.axis("off")
        band.text(
            0,
            0.12,
            f"{rec['label']}   /   {rec['mainline_family']} demand   /   profile {rec['profile']:02d}, traffic seed {rec['traffic_seed']}",
            va="center",
            weight="bold",
            fontsize=11,
            color="#354749",
        )
        band.text(
            1,
            0.12,
            f"Relative L2 error    density {rec['density_l2']:.1%}   ·   exit flow {rec['flow_l2']:.1%}",
            va="center",
            ha="right",
            fontsize=10,
            color="#354749",
        )
        axes = [fig.add_subplot(grid[2 * i + 1, j]) for j in range(4)]
        for key, color, style in (
            ("mainline_demand", "main", "-"),
            ("ramp_inflow_vph", "meter", "-"),
            ("ramp_arrival", "arrivals", "--"),
        ):
            axes[0].stairs(a[key], edges, baseline=None, color=COLORS[color], lw=1.5, linestyle=style)
        for ax, field in zip(axes[1:3], (a["density"], rho)):
            im = ax.imshow(
                field,
                origin="lower",
                aspect="auto",
                extent=extent,
                cmap="Blues",
                vmin=0,
                vmax=vmax,
                interpolation="nearest",
            )
            ax.axhline(merge / 1000, color="#344649", ls=(0, (4, 3)), lw=0.85)
            ax.set_yticks([0.5, 1, 1.5])
        axes[1].set_ylabel("Position (km)")
        axes[3].plot(mid, a["outflow_vph"], color=COLORS["truth"], lw=1.35)
        axes[3].plot(mid, q, color=COLORS["model"], lw=1.65)
        for ax in (axes[0], axes[3]):
            ax.set_ylim(0, flow_limit * 1.035)
            ax.set_yticks(np.arange(0, flow_limit + 1, 2000))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
            ax.set_ylabel("Flow (veh/h)")
            ax.grid(color="#DDE3E2", lw=0.65)
            ax.set_axisbelow(True)
        for ax in axes:
            ax.set_xlim(edges[0], edges[-1])
            ax.set_xticks([0, 15, 30, 45, 60])
            ax.tick_params(length=3, pad=3, labelsize=9.5)
            if i == last:
                ax.set_xlabel("Time (min)")
    cax = fig.add_axes([0.060, 0.043, 0.210, 0.013])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=np.arange(0, vmax + 1, 10))
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=9.2, length=2)
    fig.text(0.284, 0.049, "Density (veh/km/lane)", va="center", fontsize=10)
    fig.add_artist(
        Line2D([0.494, 0.524], [0.049, 0.049], transform=fig.transFigure, color="#344649", ls="--", lw=1)
    )
    fig.text(0.531, 0.049, f"Ramp merge at {merge / 1000:.1f} km", va="center", fontsize=10)
    for suffix in ("png", "pdf"):
        fig.savefig(out.with_suffix("." + suffix), dpi=190, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=REPO / "m14/runs/m15_busy_baselines")
    parser.add_argument("--out", type=Path, default=REPO / "output/pdf/m15_deeponet_field_demo")
    args = parser.parse_args()
    root = args.run.resolve()
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    sys.path.insert(0, str(root / "src"))
    os.environ["PYTHONPATH"] = str(root / "src")
    torch.set_num_threads(1)
    series, stations, dt, merge, model = replay(root)
    draw(series, stations, dt, merge, out)
    print(json.dumps({"ensemble": str(model.relative_to(root)), "cases": [v[0] for v in series]}, indent=2))


if __name__ == "__main__":
    main()
