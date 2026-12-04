"""Generate keyed high-load SUMO runs and replay the archived M15 policy evaluations."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / "m14/runs/m15_busy_baselines"
OUT = REPO / "m14/runs/m15_merge_density"
FOLDER = ROOT / "runs/study/deeponet/eval"


def make_jobs():
    from audit import verified_request

    from sumo_env.demand_profiles import ProfileFamily

    jobs = []
    references = {}
    for name in ("test", "ood"):
        log = FOLDER / f"A1_s0_{name}.jsonl"
        profs = json.loads((ROOT / f"configs/profiles/{name}.json").read_text())[
            "profiles"
        ]
        req = verified_request(log, {(p["set"], p["index"]): p for p in profs})
        env = req["environment"]
        rows = list(map(json.loads, log.read_text().splitlines()))
        for job in req["jobs"]:
            folder = OUT / f"policy_{name}"
            jobs.append(dict(job, out_dir=str(folder)))
            references[job["name"]] = next(
                r
                for r in rows
                if r["profile_index"] == job["profile"]["index"]
                and r["sumo_seed"] == job["sumo_seed"]
            )
    policy = jobs[0]["policy"]
    family = ProfileFamily.load(ROOT / "configs/demand.yaml")
    train_jobs = []
    for split, first, count in (
        ("extra_train", 3500000, 144),
        ("extra_val", 3600000, 48),
        ("seed_stress", 3700000, 12),
    ):
        accepted, draw = 0, first
        while accepted < count:
            profile = family.sample_by_key("train", draw).to_dict()
            draw += 1
            load = (
                np.array(profile["mainline_vph_blocks"]) / 3
                + profile["ramp_vph_blocks"]
            )
            if load.max() < 2450:
                continue
            u = (0.75, 0.90, 1.0)[accepted % 3]
            controller = {"controller": {"type": "constant", "u": u}}
            if split != "seed_stress" and accepted % 4 == 3:
                controller = {"policy": policy}
            seeds = range(7101, 7106) if split == "seed_stress" else [draw + 51]
            for seed in seeds:
                train_jobs.append(
                    dict(
                        name=f"{split}_{draw - 1}_{seed}",
                        profile=profile,
                        sumo_seed=seed,
                        out_dir=str(OUT / split),
                        **controller,
                    )
                )
            accepted += 1
    return train_jobs + jobs, {**env, "sumo_backend": "libsumo"}, references


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    os.environ["PATH"] = (
        str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    )
    os.environ["PYTHONPATH"] = str(ROOT / "src")
    sys.path.insert(0, str(ROOT / "src"))
    from sumo_env.parallel_rollouts import run_jobs

    jobs, env, references = make_jobs()
    for folder in {j["out_dir"] for j in jobs}:
        Path(folder).mkdir(parents=True, exist_ok=True)
    missing = [
        j for j in jobs if not (Path(j["out_dir"]) / (j["name"] + ".npz")).exists()
    ]
    if missing:
        run_jobs(
            missing,
            env,
            workers=args.workers,
            network_root=str(OUT / "networks"),
            chunksize=1,
        )
    for j in jobs:
        with np.load(Path(j["out_dir"]) / (j["name"] + ".npz")) as a:
            meta = json.loads(str(a["meta"]))
            assert (
                int(a["num_mainline_lanes"]) == 3 and meta["metrics"]["teleports"] == 0
            )
            assert (
                meta["profile"]["index"] == j["profile"]["index"]
                and meta["sumo_seed"] == j["sumo_seed"]
            )
            for k in (
                "tts_veh_h",
                "rho_max",
                "return",
                "jam_steps",
                "served_veh",
                "mean_action",
            ):
                if j["name"] in references:
                    np.testing.assert_allclose(
                        meta["metrics"][k], references[j["name"]][k], atol=1e-5, rtol=0
                    )
    print(f"Verified {len(jobs)} runs, including {len(references)} archived replays.")


if __name__ == "__main__":
    main()
