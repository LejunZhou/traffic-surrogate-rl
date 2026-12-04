"""Create independent three-lane SUMO cohorts with long periods of high demand."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from merge_density_rollouts import FOLDER, REPO, ROOT

OUT = REPO / "m14/runs/m15_queue_duration"
SPLITS = {"train": (6100000, 768), "dev": (6200000, 128), "blind": (6300000, 192)}


def jobs():
    from audit import verified_request

    from sumo_env.demand_profiles import ProfileFamily

    profiles = json.loads((ROOT / "configs/profiles/test.json").read_text())["profiles"]
    req = verified_request(
        FOLDER / "A1_s0_test.jsonl", {(p["set"], p["index"]): p for p in profiles}
    )
    env = {**req["environment"], "sumo_backend": "libsumo"}
    family = ProfileFamily.load(ROOT / "configs/demand.yaml")
    all_jobs = []
    seen = set()
    for split, (draw, count) in SPLITS.items():
        for i in range(count):
            while True:
                draw += 1
                profile = family.sample_by_key("train", draw)
                load = profile.mainline_blocks + profile.ramp_blocks
                if load.max() >= 6200 and (load > 5650).sum() >= 2:
                    break
            rng = np.random.default_rng(draw)
            if (i // 2) % 2:
                peak = int(load.argmax())
                repeats = int(rng.integers(2, 6))
                order = np.insert(np.arange(12), peak, [peak] * repeats)
                # Retain the cooling tail whenever possible, trimming low demand from the start.
                start = min(repeats, max(0, peak - 2))
                order = order[start : start + 12]
                profile.mainline_blocks = profile.mainline_blocks[order]
                profile.ramp_blocks = profile.ramp_blocks[order]
                profile.params["extended_peak_blocks"] = repeats
            key = (profile.mainline_blocks.tobytes(), profile.ramp_blocks.tobytes())
            if key in seen:
                raise RuntimeError("duplicate boundary demand profile")
            seen.add(key)
            if i % 2 == 0:
                control = {"policy": req["jobs"][0]["policy"]}
            elif (i // 4) % 2 == 0:
                control = {
                    "controller": {
                        "type": "constant",
                        "u": float(rng.uniform(0.60, 1.0)),
                    }
                }
            else:
                # Release the meter, then tighten it at a separately drawn time to induce recovery.
                rates = [
                    rng.uniform(0.35, 0.65),
                    rng.uniform(0.78, 1),
                    rng.uniform(0.35, 0.72),
                ]
                a = int(rng.integers(12, 48))
                b = int(rng.integers(a + 18, 105))
                sched = np.repeat(rates, [a, b - a, 120 - b])
                control = {
                    "controller": {"type": "schedule", "schedule": sched.tolist()}
                }
            all_jobs.append(
                dict(
                    name=f"{split}_{i:04d}",
                    out_dir=str(OUT / split),
                    profile=profile.to_dict(),
                    sumo_seed=draw + 133,
                    **control,
                )
            )
    return all_jobs, env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    os.environ["PATH"] = (
        str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    )
    os.environ["PYTHONPATH"] = str(ROOT / "src")
    sys.path.insert(0, str(ROOT / "src"))
    from sumo_env.parallel_rollouts import run_jobs

    all_jobs, env = jobs()
    for k in SPLITS:
        (OUT / k).mkdir(parents=True, exist_ok=True)
    missing = [
        j for j in all_jobs if not (Path(j["out_dir"]) / (j["name"] + ".npz")).exists()
    ]
    if missing:
        run_jobs(
            missing,
            env,
            workers=args.workers,
            network_root=str(OUT / "net"),
            chunksize=1,
        )
    for j in all_jobs:
        with np.load(Path(j["out_dir"]) / (j["name"] + ".npz")) as z:
            m = json.loads(str(z["meta"]))
            assert (
                m["sumo_seed"] == j["sumo_seed"] and int(z["num_mainline_lanes"]) == 3
            )
            assert (
                m["profile"]["mainline_vph_blocks"]
                == j["profile"]["mainline_vph_blocks"]
            )
            assert m["profile"]["ramp_vph_blocks"] == j["profile"]["ramp_vph_blocks"]
            if "policy" in j:
                assert m["policy"] == j["policy"] and m["controller"]["type"] == "policy"
            else:
                assert m["controller"] == j["controller"]
            assert m["metrics"]["teleports"] == 0 and z["density"].shape == (19, 120)
    print(f"Verified {len(all_jobs)} SUMO runs.")


if __name__ == "__main__":
    main()
