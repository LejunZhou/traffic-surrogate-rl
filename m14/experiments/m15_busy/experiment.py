"""Schedule the six arms on the same frozen three-lane benchmark. Reruns reuse verified stages."""

import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent
FAMILIES = ["deeponet", "gru_direct", "ctm_calibrated", "mlp", "fno", "ctm_residual"]


def launch(stage, fam, workers, seed=None):
    args = [
        sys.executable,
        "-u",
        "scripts/run_dynamics_baseline.py",
        fam,
        "--stage",
        stage,
        "--workers",
        str(workers),
        "--torch-threads",
        "1",
    ]
    if seed is not None:
        args += ["--seeds", str(seed)]
    if os.environ.get("M14_RECOVER_INTERRUPTED") == "1":
        args.append("--recover-interrupted")
    log = ROOT / "logs" / f"{fam}_{stage}{'_s' + str(seed) if seed is not None else ''}.log"
    with log.open("a") as f:
        subprocess.run(args, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)
    return (stage, fam, seed)


def initialize_hybrid():
    folder = ROOT / "runs/ctm_calibrated/round0"
    p = ROOT / "configs/ctm_residual.yaml"
    cfg = yaml.safe_load(p.read_text())
    pars = []
    cost = 0.0
    for m in range(5):
        d = folder / f"member_{m}"
        c = torch.load(d / "best.pt", map_location="cpu", weights_only=False)
        pars.append(c["config"]["model"]["params"])
        with (d / "metrics.csv").open() as f:
            cost += float(list(csv.DictReader(f))[-1]["wall_s"])
    cfg["model"]["member_params"] = pars
    cfg["output"]["initial_calibration_s"] = cost
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))


def main():
    (ROOT / "logs").mkdir(exist_ok=True)
    split = json.loads((ROOT / "data/round0/split_index.json").read_text())
    assert sum(len(split[s]) for s in ("train", "val", "test")) == 692
    done = {f: set() for f in FAMILIES}
    pending = set()
    with (
        ThreadPoolExecutor(5) as fit,
        ThreadPoolExecutor(6) as policies,
        ThreadPoolExecutor(2) as evaluation,
    ):
        for fam in FAMILIES[:-1]:
            w = 5 if fam in ("deeponet", "gru_direct") else 3
            pending.add(fit.submit(launch, "train", fam, w))
        while pending:
            ready, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in ready:
                pending.remove(future)
                stage, fam, seed = future.result()
                print(time.strftime("%H:%M:%S"), stage, fam, seed, flush=True)
                if stage == "train":
                    if fam == "ctm_calibrated":
                        initialize_hybrid()
                        pending.add(fit.submit(launch, "train", "ctm_residual", 3))
                    for s in range(3):
                        pending.add(policies.submit(launch, "ppo", fam, 3, s))
                elif stage == "ppo":
                    done[fam].add(seed)
                    if len(done[fam]) == 3:
                        pending.add(evaluation.submit(launch, "evaluate", fam, 4))
                elif stage == "evaluate":
                    pending.add(evaluation.submit(launch, "report", fam, 2))


if __name__ == "__main__":
    main()
