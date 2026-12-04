"""Verify and summarize the six-model M15b experiment from the underlying SUMO records."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

NAMES = {
    "deeponet": "DeepONet",
    "gru_direct": "GRU-direct",
    "mlp": "MLP",
    "fno": "FNO",
    "ctm_calibrated": "Calibrated CTM",
    "ctm_residual": "Hybrid CTM",
}


def read(p):
    return json.loads(p.read_text())


def rows(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def summary(v):
    return {
        "mean": float(np.mean(v)),
        "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
        "per_seed": list(map(float, v)),
    }


def paired(a, b, keys):
    from build_paper_tables import seed_reduction

    result = seed_reduction([np.column_stack((x, y)) for x, y in zip(a, b)])
    groups = sorted({k[:2] for k in keys})
    blocks = [[i for i, k in enumerate(keys) if k[:2] == p] for p in groups]
    assert all(len(i) == 3 for i in blocks)
    x = a[:, blocks].mean(axis=2)
    y = b[:, blocks].mean(axis=2)
    rng = np.random.default_rng(0)
    seeds = rng.integers(0, len(a), (5000, len(a), 1))
    profiles = rng.integers(0, len(groups), (5000, 1, len(groups)))
    delta = 100 * (1 - x[seeds, profiles].mean((1, 2)) / y[seeds, profiles].mean((1, 2)))
    result["profile_cluster_ci95_pct"] = np.quantile(delta, [0.025, 0.975]).tolist()
    return result


def verified_request(path, schedule):
    req = read(path.with_suffix(".request.json"))
    assert req["output_sha256"] == sha(path) and req["status"] == "complete"
    for job in req["request"]["jobs"]:
        profile = job["profile"]
        assert profile == schedule[profile["set"], profile["index"]]
        assert job["sumo_seed"] in profile["sumo_seeds"]
    return req["request"]


def verify_policy(root, fam, seed, split):
    p = root / f"runs/aggregation/{fam}_s{seed}"
    study = read(p / "study.json")
    rounds = read(p / "rounds.json")
    selected = max(rounds, key=lambda d: d["best_sumo_val"])
    assert len(rounds) == study["rounds"] and selected["round"] == study["A1_round"]
    assert 1 <= len(rounds) <= study["rounds_cap"] == 5
    policy_sha = sha(p / "A1_final.zip")
    assert policy_sha == sha(Path(selected["selected_path"]))
    for j, d in enumerate(rounds, 1):
        dev = rows(p / f"agg_r{j}.jsonl")
        assert len(dev) == 54 and d["cumulative_ee"] == 692 + 54 * j
        assert d["dataset_ee"] == 692 and d["aggregation_ee"] == 54 * j
        original = Path(d["selected"]["path"])
        assert sha(original) == sha(Path(d["selected_path"]))
        chosen_returns = [row["return"] for row in dev if row["policy"] == str(original)]
        assert len(chosen_returns) == 18 and np.isclose(np.mean(chosen_returns), d["best_sumo_val"])
        assert len({(r["policy"], r["profile_index"], r["sumo_seed"]) for r in dev}) == 54
        assert all(r["profile_set"] == "val" for r in dev)
        assert len({r["policy"] for r in dev}) == 3
        for m in range(5):
            save = read(p / f"ensemble_r{j}/member_{m}/train_files.json")
            files = [Path(f) for f in save["train"]]
            draws = np.random.default_rng(m).integers(0, len(split["train"]), len(split["train"]))
            assert Counter(f.name for f in files if f.parent.name == "round0") == Counter(
                split["train"][i] for i in draws
            )
            assert Counter(f.parent.name for f in files) == {"round0": len(draws), f"rollouts_r{j}": 54}
            assert {Path(f).name for f in save["val"]} == set(split["val"])
    return {
        "rounds": len(rounds),
        "selected_round": study["A1_round"],
        "budget": 692 + 54 * len(rounds),
        "policy_sha": policy_sha,
        "validation_return": study["best_sumo_val"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, default=Path(__file__).resolve().parent)
    args = ap.parse_args()
    root = args.run.resolve()
    sys.path.insert(0, str(root / "scripts"))
    sys.path.insert(0, str(root / "src"))
    import torch
    from build_paper_tables import _key, table1

    split = read(root / "data/round0/split_index.json")
    selection = {}
    fields = {}
    cost = {}
    data_s = sum(
        float(r["wall_s"])
        for ledger in ("busy_e0", "busy_round0")
        for r in rows(root / f"runs/ledger/{ledger}.jsonl")
    )

    def initial_params(family, member):
        checkpoint = root / f"runs/{family}/round0/member_{member}/best.pt"
        return torch.load(checkpoint, map_location="cpu", weights_only=False)["config"]["model"]["params"]

    for member in range(5):
        assert initial_params("ctm_residual", member) == initial_params("ctm_calibrated", member)
    for fam in NAMES:
        for m in range(5):
            member_files = read(root / f"runs/{fam}/round0/member_{m}/train_files.json")
            draws = np.random.default_rng(m).choice(split["train"], len(split["train"]), replace=True)
            assert list(draws) == member_files["train"] and member_files["val"] == split["val"]
        selection[fam] = [verify_policy(root, fam, s, split) for s in range(3)]
        model_report = read(root / f"runs/study/{fam}/summary.json")
        cost[fam] = summary(
            [float(model_report["per_seed"][str(s)]["compute_h"]) + data_s / 3600 for s in range(3)]
        )
        folders = [
            root / f"runs/aggregation/{fam}_s{s}/ensemble_r{p['rounds']}"
            for s, p in enumerate(selection[fam])
        ]
        fields[fam] = {}
        for stage, paths in [("round0", [root / f"runs/{fam}/round0"]), ("final", folders)]:
            result = []
            for p in paths:
                r = rows(p / "eval_test_rows.jsonl")
                assert len(r) == len(split["test"]) and {Path(v["file"]).name for v in r} == set(
                    split["test"]
                )
                result.append(table1(p)["splits"]["test"])
            fields[fam][stage] = {
                k: summary([v[k] for v in result])
                for k in ("rel_l2_density", "rel_l2_flow", "return_rel_err")
            }
    results = {}
    comparisons = {}
    counts = {}
    by_load = {}
    e0_constant = read(root / "inputs_verified.json")["best_single_constant_by_e0_counted_tts"]
    fixed_meter = f"u={int(e0_constant[1:]) / 100:.1f}"
    for part in ("test", "ood"):
        profile_file = root / f"configs/profiles/{part}.json"
        assert sha(profile_file) == read(root / "frozen_profiles.json")[profile_file.name]
        profiles = read(profile_file)["profiles"]
        schedule = {(p["set"], p["index"]): p for p in profiles}
        keys = sorted((p["set"], p["index"], s) for p in profiles for s in p["sumo_seeds"])
        assert len(keys) == len(set(keys)) == (90 if part == "test" else 36)
        constants_file = root / f"runs/constants/{part}.jsonl"
        verified_request(constants_file, schedule)
        constants = rows(constants_file)
        methods = [*NAMES, fixed_meter, "u=1.0"]
        matrices = {}
        counts[part] = 0
        for fam in methods:
            scores = []
            queues = []
            detector = []
            breakdowns = []
            teleports = []
            for seed in range(1 if fam.startswith("u=") else 3):
                if fam.startswith("u="):
                    rr = [r for r in constants if r["policy"] == fam]
                else:
                    path = root / f"runs/study/{fam}/eval/A1_s{seed}_{part}.jsonl"
                    req = verified_request(path, schedule)
                    assert (
                        req["dependencies"][str(root / f"runs/aggregation/{fam}_s{seed}/A1_final.zip")]
                        == selection[fam][seed]["policy_sha"]
                    )
                    rr = rows(path)
                    counts[part] += len(rr)
                keyed = {_key(r): r for r in rr}
                assert len(rr) == len(keyed) == len(keys) and set(keyed) == set(keys)
                vec = np.array([keyed[k]["tts_veh_h"] for k in keys])
                assert np.isfinite(vec).all() and vec.min() > 0
                scores.append(vec)
                queues.append(np.mean([r["episode_queue_mean"] for r in rr]))
                detector.append(float(np.mean([r["detector_tts_veh_h"] for r in rr])))
                breakdowns.append(sum(r["breakdown"] for r in rr))
                teleports.append(sum(r["teleports"] for r in rr))
            matrices[fam] = np.array(scores if len(scores) == 3 else scores * 3)
            results.setdefault(fam, {})[part] = {
                "tts": summary([v.mean() for v in scores]),
                "queue": summary(queues),
                "detector_tts": summary(detector),
                "breakdowns": breakdowns,
                "teleports": teleports,
            }
        # Preserve common profiles and their three traffic draws in the clustered intervals.
        contrasts = [(f, "deeponet") for f in NAMES if f != "deeponet"] + [
            ("ctm_residual", "ctm_calibrated")
        ]
        contrasts.extend((f, control) for f in NAMES for control in (fixed_meter, "u=1.0"))
        for fam, ref in contrasts:
            comparisons.setdefault(f"{fam}_vs_{ref}", {})[part] = paired(matrices[fam], matrices[ref], keys)
        high_load = {
            p["index"]
            for p in profiles
            if max(d / 3 + r for d, r in zip(p["mainline_vph_blocks"], p["ramp_vph_blocks"])) > 2450
        }
        by_load[part] = {}
        for label, selected_profiles in (
            ("above_2450", high_load),
            ("at_or_below_2450", {p["index"] for p in profiles} - high_load),
        ):
            mask = [key[1] in selected_profiles for key in keys]
            by_load[part][label] = {
                "n_profiles": len(selected_profiles),
                "mean_tts_veh_h": {
                    family: float(matrix[:, mask].mean()) for family, matrix in matrices.items()
                },
            }
    assert counts == {"test": 1620, "ood": 648}
    report = {
        "input_checks": read(root / "inputs_verified.json"),
        "policy_selection": selection,
        "policy_transfer": results,
        "paired_reductions": comparisons,
        "by_predefined_merge_load": by_load,
        "heldout_prediction": fields,
        "accounted_compute_hours": cost,
        "new_policy_evaluations": counts,
        "initial_data_summed_compute_seconds": data_s,
    }
    (root / "results_verified.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(root / "results_verified.json")


if __name__ == "__main__":
    main()
