"""Rebuild the three-lane M15 version of the submitted controller comparison."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from audit import read, rows, sha, summary, verified_request
from direct_sumo import checkpoint, folder

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / "m14/runs/m15_busy_baselines"
OUT = REPO / "m14/runs/m15_table2"
RUN = ROOT / "runs"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def profiles(split):
    file = ROOT / f"configs/profiles/{split}.json"
    assert sha(file) == read(ROOT / "frozen_profiles.json")[file.name]
    return {(p["set"], p["index"]): p for p in read(file)["profiles"]}


def prescribed():
    from rl.profile_eval import evaluate_on_profiles, load_set

    os.environ["PATH"] = (
        str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    )
    os.environ["PYTHONPATH"] = str(ROOT / "src")
    OUT.mkdir(exist_ok=True)
    for split in ("test", "ood"):
        req = verified_request(RUN / f"constants/{split}.jsonl", profiles(split))
        env = dict(req["environment"], sumo_backend="libsumo")
        evaluate_on_profiles(
            ["u=0.0", "u=0.5"],
            load_set(split, ROOT),
            env,
            OUT / f"{split}.jsonl",
            workers=7,
            purpose=f"eval_{split}",
            study="m15_paper_constants",
            project_root=ROOT,
            network_root=str(OUT / f"network_{split}"),
            quiet=True,
        )


METRICS = ("tts", "mean_queue", "max_queue")
NAMES = {
    "ctm_calibrated": "Calibrated CTM-PPO",
    "ctm_residual": "Hybrid CTM-PPO",
    "mlp": "MLP-PPO",
    "fno": "Compact FNO-PPO",
    "gru_direct": "GRU-direct-PPO",
    "deeponet": "DeepONet-PPO",
}
BASE = REPO / "output/pdf/m15_controller_table2"


def traffic(path, policy, split):
    from build_paper_tables import traffic_metrics

    schedule = profiles(split)
    req = verified_request(path, schedule)
    if policy in req["dependencies"]:
        assert sha(Path(policy)) == req["dependencies"][policy]
    records = [r for r in rows(path) if r["policy"] == policy]
    actual = sorted((r["profile_index"], r["sumo_seed"]) for r in records)
    expected = sorted(
        (p["index"], s) for p in schedule.values() for s in p["sumo_seeds"]
    )
    assert actual == expected and len(actual) == (90 if split == "test" else 36)
    assert req["environment"]["count_system_tts"] and all(
        r["teleports"] == 0 for r in records
    )
    assert all("episode_queue_mean" in r and "episode_queue_max" in r for r in records)
    metrics = traffic_metrics(records)
    assert all(np.isfinite(metrics[k]) for k in METRICS)
    return metrics


def pilot_cost():
    runs = []
    for f in sorted((ROOT / "data/round0").glob("e0_constant_*.npz")):
        with np.load(f) as z:
            m = json.loads(str(z["meta"]))
            assert m["e0"] == "capacity"
            runs.append(
                (
                    m["profile_draw"],
                    m["controller"]["u"],
                    m["metrics"]["tts_veh_h"],
                    m["wall_s"],
                )
            )
    assert len({(i, v) for i, v, _, _ in runs}) == len(runs) == 132
    best = min(
        sorted({v for _, v, _, _ in runs}),
        key=lambda v: np.mean([tts for _, u, tts, _ in runs if u == v]),
    )
    assert best == 0.8
    return len(runs), sum(t for _, _, _, t in runs) / 3600


def direct_cost(seed, budget, selection):
    record = selection[budget]
    train = rows(RUN / f"ledger/m15_direct_s{seed}.jsonl")[: record["train"]]
    assert all(r["purpose"] == "direct_ppo" for r in train)
    candidates = {str(checkpoint(ROOT, seed, i)) for i in record["candidates"]}
    val = [
        r for r in rows(folder(ROOT, seed) / "val.jsonl") if r["policy"] in candidates
    ]
    assert (
        len(train) == record["train"]
        and len(val) == record["validation"] == len(candidates) * 18
    )
    return len(train) + len(val), sum(r["wall_s"] for r in train + val) / 3600


def aggregate():
    archive = read(REPO / "_progress/m15_busy_surrogate_baselines_results.json")
    direct = read(RUN / "study/direct_sumo/results_verified.json")
    result = {}

    def add(name, seeds, partvals):
        row = {
            "episodes": summary([e for e, h in seeds]),
            "hours": summary([h for e, h in seeds]),
        }
        for part, points in partvals.items():
            row[part] = {key: summary([pt[key] for pt in points]) for key in METRICS}
        result[name] = row

    for value in (0.0, 0.5, 0.8, 1.0):
        name = f"Constant u = {value:g}"
        cost = pilot_cost() if value == 0.8 else (0, 0.0)
        d = OUT if value in (0.0, 0.5) else RUN / "constants"
        add(
            name,
            [cost],
            {
                p: [traffic(d / f"{p}.jsonl", f"u={value:.1f}", p)]
                for p in ("test", "ood")
            },
        )
    for budget in ("matched", "standard"):
        costs = []
        parts = {"test": [], "ood": []}
        for seed in range(3):
            sd = folder(ROOT, seed)
            selection = read(sd / "selection.json")
            costs.append(direct_cost(seed, budget, selection))
            policy = selection[budget]["chosen"]["path"]
            for p, metrics in parts.items():
                metrics.append(traffic(sd / f"{p}.jsonl", policy, p))
        name = f"Direct SUMO-PPO ({budget})"
        add(name, costs, parts)
        for p in parts:
            for k, ref in (("tts", "tts"), ("mean_queue", "queue")):
                np.testing.assert_allclose(
                    result[name][p][k]["per_seed"],
                    direct["policy_transfer"][budget][p][ref]["per_seed"],
                )
    for family, name in NAMES.items():
        d = RUN / "study" / family
        recorded = next(iter(read(d / "summary.json")["table2"].values()))
        sel = archive["policy_selection"][family]
        costs = list(
            zip(
                [s["budget"] for s in sel],
                archive["accounted_compute_hours"][family]["per_seed"],
                strict=True,
            )
        )
        parts = {
            p: [
                traffic(
                    d / f"eval/A1_s{s}_{p}.jsonl",
                    str(RUN / f"aggregation/{family}_s{s}/A1_final.zip"),
                    p,
                )
                for s in range(3)
            ]
            for p in ("test", "ood")
        }
        add(name, costs, parts)
        for p in parts:
            for k in METRICS:
                np.testing.assert_allclose(
                    result[name][p][k]["per_seed"], recorded[p][k]["per_seed"]
                )
        np.testing.assert_allclose(
            recorded["compute_h"]["per_seed"]
            + np.full(3, archive["initial_data_summed_compute_seconds"] / 3600),
            result[name]["hours"]["per_seed"],
        )
    mpc = read(REPO / "m14/runs/m15_mpc/summary.json")
    assert mpc["solve_seconds"]["decisions"] == 378 * 120
    add("Surrogate-MPC", mpc["model_costs"], mpc["seed_metrics"])
    return result


def cells(row):
    vals = []
    for split in ("test", "ood"):
        for k in METRICS:
            v = row[split][k]
            val = f"{v['mean']:.2f}"
            if len(v["per_seed"]) > 1:
                val += f" ± {v['sd']:.2f}"
            vals.append(val)
    return [*vals, f"{row['episodes']['mean']:,.0f}", f"{row['hours']['mean']:.2f}"]


NOTES = [
    "Each policy seed was evaluated on 30 in-distribution and 12 out-of-distribution profiles, each with three traffic seeds. Learned rows show mean ± sample SD across three policy seeds.",
    "TTS is full-episode total time spent in vehicle-hours. Queues count ramp vehicles. Max queue is the mean of the one-second peak from each episode.",
    "Costs are means per policy seed and exclude final testing. The 0.8 meter was selected in a 132-run sweep. The 944-episode mean corresponds to 962, 908 and 962 runs.",
    "Surrogate costs include the shared 692 initial runs. Direct PPO hours sum simulator training and validation episode times and exclude gradient updates.",
    "MPC uses the final DeepONet ensembles and a 10-minute horizon with known demand. Its cost covers inherited data and plant fitting. Online planning time is reported separately.",
    "The congestion-augmented DeepONet was tested with a frozen policy. A PPO policy trained on that update, ALINEA and PI-ALINEA remain unevaluated here.",
]


def export():
    result = aggregate()
    BASE.parent.mkdir(parents=True, exist_ok=True)
    (OUT / "table.json").write_text(json.dumps(result, indent=2) + "\n")
    top = r"""\begin{table*}[t]
\centering
\caption{Three-lane M15 controller comparison in microscopic SUMO.}
\label{tab:m15_controller_comparison}
\scriptsize
\setlength{\tabcolsep}{1.5pt}
\renewcommand{\arraystretch}{1.15}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l*{8}{c}@{}}
\hline
Method & \multicolumn{3}{c}{In-distribution} & \multicolumn{3}{c}{Out-of-distribution} & \multicolumn{2}{c}{Training cost} \\
\cline{2-4}\cline{5-7}\cline{8-9}
& TTS & Mean queue & Max queue & TTS & Mean queue & Max queue & SUMO runs & Compute \\
& (veh h) & (veh) & (veh) & (veh h) & (veh) & (veh) & (episodes) & (h) \\
\hline
"""
    body = []
    best = {split: min(result, key=lambda n: result[n][split]["tts"]["mean"]) for split in ("test", "ood")}
    for name, row in result.items():
        vals = cells(row)
        if name.startswith("Direct SUMO-PPO (matched)") or name == "Calibrated CTM-PPO":
            body.append(r"\hline")
        texvals = ["$" + s.replace(" ± ", r"\pm ") + "$" for s in vals]
        for j, split in ((0, "test"), (3, "ood")):
            if name == best[split]:
                texvals[j] = r"$\mathbf{" + texvals[j][1:-1] + "}$"
        body.append(" & ".join([name, *texvals]) + r" \\")
    notes = " ".join(NOTES).replace(" ± ", r" $\pm$ ")
    BASE.with_suffix(".tex").write_text(
        top
        + "\n".join(body)
        + "\n"
        + r"\hline\end{tabular*}"
        + "\n"
        + r"\parbox{\textwidth}{\footnotesize "
        + notes
        + "}\n"
        + r"\end{table*}"
        + "\n"
    )
    report = REPO / "_progress/m15_controller_table2_progress.md"
    header = "# M15 controller comparison in microscopic SUMO\n\n[One-page PDF](../output/pdf/m15_controller_table2.pdf) · [LaTeX table](../output/pdf/m15_controller_table2.tex)\n\n"
    md = [
        "| Method | ID TTS | ID mean queue | ID max queue | OOD TTS | OOD mean queue | OOD max queue | SUMO episodes | Compute (h) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in result.items():
        md.append("| " + " | ".join([name, *cells(row)]) + " |")
    report.write_text(
        header
        + "\n".join(md)
        + "\n\n"
        + "\n\n".join(NOTES)
        + "\n\nThe prescribed closed and half-open meters were scored on 252 additional SUMO episodes. Direct PPO used 800 training plus 162 validation runs at the matched budget and 1,000 training plus 216 validation runs at the standard budget.\n\n[Three-lane MPC evaluation and online timing](m15_mpc_progress.md) · [Raw aggregation by training seed](../m14/runs/m15_table2/table.json) · [Reproduction script](../m14/experiments/m15_busy/controller_table2.py) · [ACC manuscript table](../paper/root.tex#L759)\n"
    )
    print("\n".join(md))


def render_pdf():
    import textwrap

    from reportlab.lib import colors
    from reportlab.pdfbase.pdfmetrics import stringWidth
    from reportlab.pdfgen.canvas import Canvas

    result = read(OUT / "table.json")
    best = {split: min(result, key=lambda n: result[n][split]["tts"]["mean"]) for split in ("test", "ood")}
    width, height = 1060, 580
    c = Canvas(str(BASE.with_suffix(".pdf")), pagesize=(width, height))
    c.setTitle("Three-lane M15 controller comparison in microscopic SUMO")
    ink = colors.HexColor("#202e32")
    accent = colors.HexColor("#194646")
    c.setFillColor(ink)
    c.setFont("Times-Bold", 23)
    c.drawString(32, 542, "Three-lane controller comparison in SUMO")
    c.setFont("Helvetica", 11)
    c.drawString(32, 521, "M15 busier-ramp study    /    Held-out one-hour episodes")
    widths = [201, 105, 105, 105, 106, 106, 106, 79, 83]
    bounds = np.r_[32, 32 + np.cumsum(widths)]
    middle = (bounds[1:] + bounds[:-1]) / 2
    c.setStrokeColor(ink)
    c.line(bounds[0], 498, bounds[-1], 498)
    c.setFont("Times-Bold", 13)
    c.drawString(33, 480, "Controller")
    for label, first, last in (
        ("In-distribution", 1, 4),
        ("Out-of-distribution", 4, 7),
        ("Training cost", 7, 9),
    ):
        c.drawCentredString((bounds[first] + bounds[last]) / 2, 480, label)
        c.setLineWidth(0.5)
        c.line(bounds[first] + 4, 475, bounds[last] - 4, 475)
    for j, label in enumerate(
        (
            "TTS",
            "Mean queue",
            "Max queue",
            "TTS",
            "Mean queue",
            "Max queue",
            "SUMO runs",
            "Compute",
        )
    ):
        c.setFont("Helvetica-Bold", 9.7)
        c.drawCentredString(middle[j + 1], 460, label)
        c.setFont("Helvetica", 9)
        c.drawCentredString(
            middle[j + 1],
            446,
            ("veh h", "veh", "veh", "veh h", "veh", "veh", "episodes", "h")[j],
        )
    c.line(bounds[0], 438, bounds[-1], 438)
    y = 421
    for name, row in result.items():
        if name in ("Direct SUMO-PPO (matched)", "Calibrated CTM-PPO"):
            c.setStrokeColor(colors.HexColor("#afbbbd"))
            c.line(bounds[0], y + 13, bounds[-1], y + 13)
        if name == "DeepONet-PPO":
            c.setFillColor(colors.HexColor("#e6f1ed"))
            c.rect(bounds[0], y - 6, bounds[-1] - bounds[0], 22, fill=1, stroke=0)
        c.setFillColor(accent if name == "DeepONet-PPO" else ink)
        c.setFont("Helvetica-Bold" if name == "DeepONet-PPO" else "Helvetica", 11)
        c.drawString(34, y, name)
        for j, s in enumerate(cells(row), 1):
            font = (
                "Helvetica-Bold"
                if (j == 1 and name == best["test"]) or (j == 4 and name == best["ood"])
                else "Helvetica"
            )
            c.setFont(font, 10.5)
            assert stringWidth(s, font, 10.5) < widths[j] - 4
            c.drawCentredString(middle[j], y, s)
        y -= 20
    c.setStrokeColor(ink)
    c.line(bounds[0], y + 12, bounds[-1], y + 12)
    y -= 9
    c.setFillColor(ink)
    c.setFont("Helvetica", 9.2)
    for note in NOTES:
        for line in textwrap.wrap(note, 200):
            assert stringWidth(line, "Helvetica", 9.2) < width - 66
            c.drawString(33, y, line)
            y -= 13
    c.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prescribed", "table", "pdf"])
    args = parser.parse_args()
    {"prescribed": prescribed, "table": export, "pdf": render_pdf}[args.stage]()
