"""Recreate the single-row ACC density and flow illustration for the M15 three-lane study."""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

from merge_density_rollouts import REPO, ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(ROOT / "src"))
from plot_field_demo import relative_l2
from queue_duration_model import DurationDeepONet, sustained
from queue_duration_rollouts import OUT


def select_episodes():
    events = json.loads((OUT / "results.json").read_bytes())["events"]["fresh_blind"]
    candidates = []
    cleared = []
    for event in events:
        if event["policy"] or event["sumo"]["minutes"] == 0:
            continue
        with np.load(OUT / "blind" / (event["name"] + ".npz")) as trace:
            meta = json.loads(trace["meta"].item())
            if meta["controller"]["type"] != "schedule":
                continue
            candidates.append(event)
            if np.all(trace["density"][:, -10:] <= 30):
                cleared.append(event)

    def nearest_median(events):
        median = np.median([e["sumo"]["minutes"] for e in events])
        return min(events, key=lambda e: (abs(e["sumo"]["minutes"] - median), e["name"]))

    first = nearest_median(candidates)
    second = nearest_median([e for e in cleared if e["name"] != first["name"]])
    return [("", first), ("_recovery", second)]


def draw(arrays, density, flow, scale, variant, suffix):
    fig = plt.figure(figsize=(20.4, 5), dpi=125, facecolor="white")
    left, sim, model, right = [
        fig.add_axes([x, 0.133, width, 0.848]) for x, width in
        [(0.045, 0.166), (0.265, 0.186), (0.546, 0.186), (0.831, 0.160)]
    ]
    t = (arrays["t_grid"] + 15) / 60
    x = arrays["x_grid"]
    for ax in (left, sim, model, right):
        ax.set(xlim=(0, 60), xticks=np.arange(0, 61, 10), xlabel="time (min)")
        ax.tick_params(colors="#555555")
        ax.spines[["top", "right"]].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#555555")
    for ax in (left, right):
        ax.grid(color="#e5e3e0", lw=0.7)
        ax.set_axisbelow(True)
    for name, label, color in [
        ("mainline_demand", "mainline demand", "#2d75cf"),
        ("ramp_arrival", "ramp arrivals", "#ee9a00"),
        ("ramp_inflow_vph", "ramp inflow (metered)", "#ee6536"),
    ]:
        left.plot(t, arrays[name], lw=2, color=color, label=label)
    left.set(ylabel="flow (veh/h)", ylim=(0, 1.34 * arrays["mainline_demand"].max()))
    left.legend(loc="upper left", frameon=False)

    for ax, field, label, cb_x in [
        (sim, arrays["density"], "SUMO", 0.460),
        (model, density, "DeepONet", 0.741),
    ]:
        im = ax.imshow(field, cmap="Blues", origin="lower", interpolation="nearest",
                       aspect="auto", extent=(0, 60, x[0] - 50, x[-1] + 50), vmin=0, vmax=scale)
        ax.set(ylabel="x (m)", yticks=np.arange(250, 1900, 250))
        ax.axhline(1300, ls="--", lw=0.85, color="#53606a")
        ax.text(0.018, 0.955, label, va="top", transform=ax.transAxes, fontsize=14,
                bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=4))
        cax = fig.add_axes([cb_x, 0.205, 0.009, 0.71])
        cb = fig.colorbar(im, cax=cax, ticks=np.arange(0, scale + 1, 10))
        cb.ax.tick_params(colors="#555555")
        cb.outline.set_edgecolor("#555555")

    right.plot(t, arrays["outflow_vph"], color="#141414", lw=2, label="SUMO exit flow")
    right.plot(t, flow, color="#0caf7e", lw=2, label="DeepONet")
    right.set(ylabel="exit flow (veh/h)", ylim=(0, 1.08 * max(arrays["outflow_vph"].max(), flow.max())))
    right.legend(loc="lower right", bbox_to_anchor=(1, 0.38), frameon=False)
    out = REPO / "output/pdf" / f"m15_deeponet_demo_{variant}{suffix}"
    title = f"Three-lane SUMO and {variant} DeepONet on held-out scheduled ramp metering"
    fig.savefig(out.with_suffix(".png"), dpi=125, metadata={"Title": title})
    fig.savefig(out.with_suffix(".pdf"), metadata={"Title": title})
    plt.close(fig)


def plot_episode(event, model, suffix):
    trace = OUT / "blind" / (event["name"] + ".npz")
    with np.load(trace) as a, torch.inference_mode():
        assert a["num_mainline_lanes"].item() == 3 and model.original.M == 5
        d, r = a["mainline_demand"][None], a["ramp_inflow_vph"][None]
        rho, flow = model.predict(d, r)
        raw_rho, raw_flow = model.original.predict_full(model.original.norm.branch_input(d, r))
        original = np.maximum(raw_rho.mean(axis=0)[0], 0)
        np.testing.assert_array_equal(flow, np.maximum(raw_flow.mean(axis=0), 0))
        fields = {"augmented": rho[0], "original": original}
        scale = 5 * np.ceil(max(np.max(f) for f in (a["density"], *fields.values())) / 5)
        for name, field in {"sumo": a["density"], **fields}.items():
            assert field.shape == (19, 120) and np.isfinite(field).all()
            minutes = sustained(field.max(axis=0)[None]).sum() / 2
            assert minutes == event[name]["minutes"]
            if name != "sumo":
                draw(a, field, flow[0], scale, name, suffix)
            print(event["name"], name, f"peak={field.max():.2f}  duration={minutes:.1f}"
                  f"  density rel L2={relative_l2(field, a['density']):.3%}")
        print(f"Exit-flow relative L2={relative_l2(flow[0], a['outflow_vph']):.3%}")


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 12, "axes.labelsize": 14, "legend.fontsize": 12,
                         "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    torch.set_num_threads(1)
    model = DurationDeepONet.load(OUT / "augmented/calibrated.pt")
    for suffix, event in select_episodes():
        plot_episode(event, model, suffix)
