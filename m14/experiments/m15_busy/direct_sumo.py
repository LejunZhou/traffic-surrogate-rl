"""Train and evaluate the direct SUMO-PPO comparator on a prepared M15 study."""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from audit import read, rows, sha

SEEDS = (0, 1, 2)
SNAPSHOT_EPISODES = tuple(range(80, 1000, 80))
BUDGETS = {"matched": (800, tuple(range(160, 801, 80))), "standard": (1000, SNAPSHOT_EPISODES)}


def folder(root, seed):
    return root / "runs/study/direct_sumo" / f"seed_{seed}"


def checkpoint(root, seed, episodes):
    return folder(root, seed) / "train/checkpoints" / f"ppo_sumo_{episodes * 120}_steps.zip"


def train(root, seed):
    from rl import sumo_env_wrapper, train_ppo

    # The original M15 snapshot and the portable replica use the same libsumo
    # adapter under different names. Each training process owns a single simulator.
    try:
        from sumo_env.parallel_rollouts import InProcessSUMO as NativeSUMO
    except ImportError:
        from sumo_env.native_transport import WorkerSUMO as NativeSUMO
    run = folder(root, seed) / "train"
    if (run / "final_model.zip").is_file():
        return
    sumo_env_wrapper.traci = NativeSUMO()
    sys.argv = [
        "train_ppo",
        "--config",
        "configs/ppo.yaml",
        "--overlay",
        "configs/env_sumo.yaml",
        "--seed",
        str(seed),
        "--total-timesteps",
        "120000",
        "--set",
        "training.eval_freq=0",
        "--set",
        "training.checkpoint_freq=9600",
        "--set",
        "training.resume=true",
        "--set",
        "training.torch_threads=1",
        "--set",
        f"env.network_dir=data/networks/direct_sumo_train_s{seed}",
        "--set",
        f"output.run_dir={run}",
        "--set",
        f"training.ledger_study=m15_direct_s{seed}",
    ]
    train_ppo.main()


def score(root, seed, split, policies, workers):
    from rl.profile_eval import evaluate_on_profiles, load_set, sumo_env_config

    out = folder(root, seed) / f"{split}.jsonl"
    network = f"data/networks/direct_sumo_{split}_s{seed}"
    cfg = sumo_env_config(root, "configs/ppo.yaml", "configs/env_sumo.yaml", network_dir=network)
    cfg["sumo_backend"] = "libsumo"
    frozen = root / f"configs/profiles/{split}.json"
    if read(root / "frozen_profiles.json")[frozen.name] != sha(frozen):
        raise ValueError(f"Frozen profiles changed: {frozen}")
    evaluate_on_profiles(
        [str(p) for p in policies],
        load_set(split, root),
        cfg,
        out,
        workers=workers,
        purpose=f"eval_{split}",
        study=f"m15_direct_eval_s{seed}",
        project_root=root,
        network_root=str(root / network),
    )
    return rows(out)


def evaluate(root, seed, workers):
    paths = {e: checkpoint(root, seed, e) for e in SNAPSHOT_EPISODES}
    dev = score(root, seed, "val", paths.values(), workers)
    from rl.profile_eval import load_set

    keys = {(p.index, p.sumo_seeds[0]) for p in load_set("val", root)}
    candidates = {}
    for episode, path in paths.items():
        subset = [r for r in dev if r["policy"] == str(path)]
        assert len(subset) == len(keys) == 18
        assert {(r["profile_index"], r["sumo_seed"]) for r in subset} == keys
        scores = np.array([r["return"] for r in subset])
        candidates[episode] = {
            "episode": episode,
            "path": str(path),
            "sha256": sha(path),
            "mean": float(scores.mean()),
            "catastrophic": int((scores < -250).sum()),
        }
    selection = {}
    for name, (budget, eligible) in BUDGETS.items():
        pool = [candidates[e] for e in eligible]
        best = max([c for c in pool if c["catastrophic"] == 0] or pool, key=lambda c: c["mean"])
        selection[name] = {
            "chosen": best,
            "candidates": list(eligible),
            "train": budget,
            "validation": 18 * len(eligible),
        }
    (folder(root, seed) / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    policies = list(dict.fromkeys(Path(v["chosen"]["path"]) for v in selection.values()))
    for part in ("test", "ood"):
        score(root, seed, part, policies, workers)


def run_seed(root, seed, workers):
    target = folder(root, seed)
    target.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve()
    for stage in ("train", "evaluate"):
        with (target / f"{stage}.log").open("a") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(script),
                    "--run",
                    str(root),
                    "--stage",
                    stage,
                    "--seed",
                    str(seed),
                    "--workers",
                    str(workers),
                ],
                cwd=root,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--stage", choices=("all", "train", "evaluate"), default="all")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=0)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    root = args.run.resolve()
    os.chdir(root)
    sys.path[:0] = [str(root / "src"), str(root / "scripts")]
    os.environ.pop("SCENARIO_OVERLAY", None)
    os.environ.update(
        PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", ""),
        PYTHONPATH=str(root / "src"),
        PROFILE_SETS_DIR=str(root / "configs/profiles"),
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        M14_TORCH_THREADS="1",
    )
    if args.stage == "all":
        with ThreadPoolExecutor(len(SEEDS)) as executor:
            list(executor.map(lambda seed: run_seed(root, seed, args.workers), SEEDS))
        from audit_direct import analyze

        print(analyze(root))
    elif args.stage == "train":
        train(root, args.seed)
    else:
        evaluate(root, args.seed, args.workers)


if __name__ == "__main__":
    main()
