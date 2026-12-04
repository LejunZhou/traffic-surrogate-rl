"""Evaluate the two fixed extreme meters for the M14 paper table.

Run with the project environment and its SUMO binaries on PATH:
  .venv-traffic-rl/bin/python scripts/eval_paper_constant_extremes.py --workers 8

Both ID and OOD trajectories are retained. Existing complete, matching
evaluations are reused; incomplete or mismatched files cause an error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rl.profile_eval import evaluate_on_profiles, sumo_env_config
from sumo_env.demand_profiles import load_profile_set
from sumo_env.rollout import load_rollout_npz


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_rows(rows, profiles, policies):
    expected = {(policy, p.set_name, p.index, seed)
                for policy in policies for p in profiles for seed in p.sumo_seeds}
    observed = [(r["policy"], r["profile_set"], r["profile_index"], r["sumo_seed"])
                for r in rows]
    assert len(observed) == len(set(observed)) == len(expected)
    assert set(observed) == expected
    for row in rows:
        u = float(row["policy"].split("=")[1])
        for key in ("tts_veh_h", "episode_queue_mean", "episode_queue_max", "served_veh"):
            assert np.isfinite(row[key]) and row[key] >= 0, (observed, key)
        assert abs(row["mean_action"] - u) < 1e-7
        assert row["queue_override_frac"] == 0
        assert row["episode_queue_max"] + 1e-6 >= row["max_queue"]
        arrays, meta = load_rollout_npz(row["file"])
        assert arrays["density"].shape == (19, 120)
        assert np.allclose(arrays["action"], u, rtol=0, atol=1e-7)
        assert meta["merge_station_lanes"] == "mainline"
        # Reconstruct full-episode metrics independently from saved arrays.
        tts = np.sum(.1 * arrays["density"].astype(float).sum(0)
                     + arrays["ramp_queue"].astype(float)
                     + arrays["pending_mainline"].astype(float)) / 120
        served = arrays["outflow_vph"].astype(float).sum() / 120
        assert np.isclose(tts, row["tts_veh_h"], rtol=0, atol=1e-8)
        assert np.isclose(served, row["served_veh"], rtol=0, atol=1e-8)
        if u == 0:
            assert np.all(arrays["ramp_inflow_vph"] == 0)
            assert np.all(np.diff(arrays["ramp_queue"]) >= 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", default="runs/eval/m14_paper_constant_extremes")
    args = parser.parse_args()
    os.chdir(ROOT)
    out = (ROOT / args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    policies = ["u=0", "u=1"]
    env = sumo_env_config(
        ROOT, scenario_overlay=["configs/rl/env_v3b.yaml"],
        network_dir=str(out / "network"),
        # Fixed policies ignore observations; no learned normalization is needed.
        extra={"density_mean": 0.0, "density_std": 1.0, "density_stats_from": None},
    )
    inputs = ["configs/rl/ppo_common.yaml", "configs/rl/env_sumo.yaml",
              "configs/rl/env_v3b.yaml", "configs/sumo/scenario_v3b.yaml",
              "configs/profiles/family_v2.yaml", "configs/profiles/v2/test.json",
              "configs/profiles/v2/ood.json", "src/rl/sumo_env_wrapper.py",
              "src/sumo_env/rollout.py", "src/sumo_env/network_builder.py",
              "src/sumo_env/demand_profiles.py", "src/rl/policy_specs.py",
              "scripts/eval_paper_constant_extremes.py"]
    provenance = {
        "scenario": "M14 v3b, 10-degree entry, D=1200 veh/h, no queue cap",
        "policies": policies, "environment": env,
        "input_sha256": {p: sha256(ROOT / p) for p in inputs},
        "sumo_version": subprocess.check_output(["sumo", "--version"], text=True).splitlines()[0],
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "queue_statistics": "Mean and peak over the 1-second SUMO queue samples",
        "tts": "Existing full-episode tts_veh_h, independently checked against saved arrays; not negative reward return",
        "training_cost": "Zero for these prespecified fixed meters; final-test evaluation is excluded",
    }
    pp = out / "provenance.json"
    if pp.exists():
        old = json.loads(pp.read_text())
        assert old == provenance, "Evaluation inputs changed; choose a new --out directory"
    else:
        pp.write_text(json.dumps(provenance, indent=2) + "\n")
    report = {"provenance": str(pp.relative_to(ROOT)), "splits": {}}
    for split in ("test", "ood"):
        profiles = load_profile_set(ROOT / f"configs/profiles/v2/{split}.json")
        path = out / f"constants_{split}.jsonl"
        if path.exists():
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        else:
            start = time.time()
            result = evaluate_on_profiles(
                policies, profiles, env, path, workers=args.workers,
                purpose=f"eval_{split}", study="m14_paper_constant_extremes",
                save_rollouts_dir=out / "rollouts" / split, project_root=ROOT,
                network_root=str(out / f"network_{split}"), quiet=False,
            )
            rows = result["rows"]
            (out / f"timing_{split}.json").write_text(json.dumps({
                "evaluation_elapsed_s": time.time() - start, "workers": args.workers,
                "n_episodes": len(rows), "included_in_training_cost": False,
            }, indent=2) + "\n")
        verify_rows(rows, profiles, policies)
        report["splits"][split] = {}
        for policy in policies:
            selected = [r for r in rows if r["policy"] == policy]
            values = {key: float(np.mean([r[key] for r in selected])) for key in (
                "tts_veh_h", "episode_queue_mean", "episode_queue_max", "served_veh", "return")}
            values.update(n_episodes=len(selected), training_sumo_episodes=0,
                          training_wall_h=0.0,
                          teleports_total=sum(r["teleports"] for r in selected),
                          discarded_mainline_total=sum(r["discarded_mainline"] for r in selected))
            report["splits"][split][policy] = values
            print(f"VERIFIED {split} {policy}: {json.dumps(values)}", flush=True)
        report_path = ROOT / "_progress/m14_paper_constant_extremes.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"COMPLETE: {report_path}", flush=True)


if __name__ == "__main__":
    main()
