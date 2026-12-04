"""Calibrate a CTM, train PPO with SUMO development checks, and evaluate transfer.

Run from m14/: python scripts/run_ctm_baseline.py --stage all --store data/round0.
Final test/OOD evaluation is a separate stage; no test observations select policies.
All new artifacts live under --out. Existing round-0 data is read only.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
for sub in ("src", "scripts"):
    sys.path.insert(0, str(ROOT / sub))

from rl.profile_eval import evaluate_on_profiles, load_set, sumo_env_config
from sumo_env.rollout_store import RolloutStore
from utils.config import load_config, merge_configs
from utils.ledger import Ledger


def resolve(path):
    p = Path(path)
    return (p if p.is_absolute() else ROOT / p).resolve()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def policy_steps(path):
    """Read SB3's recorded step count without unpickling policy weights."""
    with ZipFile(path) as archive:
        return int(json.loads(archive.read("data"))["num_timesteps"])


@contextmanager
def run_lock(out, recover_foreign=False):
    """Prevent duplicate launches; foreign-runtime locks need explicit recovery."""
    path = out / "driver.lock"
    if path.exists():
        owner = json.loads(path.read_text())
        if owner.get("host") != socket.gethostname() and not recover_foreign:
            raise RuntimeError("Another runtime owns driver.lock. Stop that runtime before using --recover-lock.")
        alive = False
        if owner.get("host") == socket.gethostname():
            try:
                os.kill(int(owner["pid"]), 0)
                alive = True
            except ProcessLookupError:
                pass
        if alive:
            raise RuntimeError(f"CTM driver already running (PID {owner['pid']})")
        path.replace(out / f"driver.lock.recovered_{time.time_ns()}")
    with path.open("x") as f:
        json.dump({"pid": os.getpid(), "host": socket.gethostname()}, f)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def timed(out, label, fn):
    """Journal measured completed work and preserve interrupted starts for cost audits."""
    journal = out / "timing.jsonl"
    token = f"{time.time_ns()}-{os.getpid()}"
    def append(row):
        with journal.open("a") as f:
            f.write(json.dumps({"id": token, "operation": label, **row}) + "\n")
    append({"event": "start", "time": time.time()})
    start = time.perf_counter()
    try:
        result = fn()
    except BaseException:
        append({"event": "failed", "wall_s": time.perf_counter() - start})
        raise
    append({"event": "complete", "wall_s": time.perf_counter() - start})
    return result


def source_hashes():
    paths = [ROOT / "scripts/run_ctm_baseline.py"]
    for pattern in ("src/surrogate/*.py", "src/rl/*.py", "src/sumo_env/*.py", "src/utils/*.py"):
        paths.extend(sorted(ROOT.glob(pattern)))
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def study_request(args):
    store = resolve(args.store)
    dependencies = [resolve(args.config), resolve(args.ctm_config), ROOT / "configs/env_ctm.yaml",
                    ROOT / "configs/scenario.yaml", ROOT / "configs/demand.yaml",
                    store / "split_index.json", store / "index.json", store / "metadata.json"]
    dependencies += [ROOT / "configs/profiles" / f"{name}.json" for name in ("val", "test", "ood")]
    for p in dependencies:
        if not p.is_file():
            raise FileNotFoundError(f"Required study input missing: {p}. Reuse the completed M14 round-0 store.")
    cfg = load_config(str(resolve(args.config)))
    scenario_path = resolve(cfg["env"]["sumo_config"])
    scenario = load_config(str(scenario_path))
    if scenario_path != ROOT / "configs/scenario.yaml":
        raise ValueError("This baseline freezes configs/scenario.yaml; use a separate M14 copy to change the scenario.")
    # The existing paper uses a single lane and occupancy-derived measurements.
    if int(scenario["network"].get("num_lanes", 1)) != 1:
        raise ValueError("CTM baseline currently supports the single-lane M14 scenario only")
    base_store = RolloutStore(store)
    if not base_store.entries or any(int(e.get("round", 0)) != 0 for e in base_store.entries):
        raise ValueError("--store must be the original nonempty round-0 store, not another method's aggregation store")
    split = json.loads((store / "split_index.json").read_text())
    trajectory_hashes = {name: sha(store / name) for name in split["train"] + split["val"]}
    return {"format_version": 1, "store": str(store), "seeds": args.seeds,
            "calibration_seed": args.calibration_seed, "steps_per_round": args.steps,
            "rounds_cap": args.rounds, "top_k": args.top_k, "stop_delta": args.stop_delta,
            "stop_patience": args.stop_patience, "adapt": not args.no_adaptation,
            "torch_threads": args.torch_threads,
            "dependencies": {str(p): sha(p) for p in dependencies},
            "training_validation_trajectory_hashes": trajectory_hashes, "source": source_hashes()}


def prepare_request(out, request, resume):
    path = out / "request.json"
    if path.exists():
        if json.loads(path.read_text()) != request:
            raise ValueError(f"Study inputs/settings/code changed: {path}. Use a new --out directory.")
        if not resume:
            raise ValueError(f"Existing study at {out}; pass --resume to reuse it")
    else:
        if any(p.name != "driver.lock" and not p.name.startswith("driver.lock.recovered_") for p in out.iterdir()):
            raise ValueError(f"Output directory contains artifacts without a request: {out}")
        atomic_json(path, request)


def rank_checkpoints(run, top_k):
    candidates = []
    with np.load(run / "eval/evaluations.npz") as data:
        for step, scores in zip(data["timesteps"], data["results"]):
            matches = list((run / "checkpoints").glob(f"*_{int(step)}_steps.zip"))
            if matches:
                candidates.append({"step": int(step), "path": str(matches[0]),
                                   "ctm_dev_return": float(scores.mean())})
    candidates.sort(key=lambda c: (-c["ctm_dev_return"], c["step"]))
    if not candidates:
        raise RuntimeError(f"No evaluated checkpoint in {run}; --steps must reach training.eval_freq")
    return candidates[:top_k]


def calibrate_model(args, store, output, previous=None):
    from surrogate.calibrate_ctm import calibrate
    from surrogate.ctm import CTMPlant
    marker = output / "complete.json"
    if marker.exists():
        if sha(output / "manifest.json") != json.loads(marker.read_text())["manifest_sha256"]:
            raise RuntimeError(f"Calibrated model changed: {output}")
        return CTMPlant.load(output)
    if output.exists():
        # Calibration has no test access; interrupted bounded search can restart safely.
        aside = output.with_name(output.name + f".interrupted_{time.time_ns()}")
        output.rename(aside)
    cfg = load_config(str(resolve(args.ctm_config)))
    cfg.setdefault("data", {})["normalization_store"] = str(resolve(args.store))
    if previous is not None:
        cfg.setdefault("model", {})["initial_params"] = json.loads((previous / "manifest.json").read_text())["params"]
    timed(resolve(args.out), f"calibrate:{output.relative_to(resolve(args.out)).as_posix()}", lambda: calibrate(
        store, ROOT / "configs/scenario.yaml", cfg, output, seed=args.calibration_seed))
    atomic_json(marker, {"manifest_sha256": sha(output / "manifest.json")})
    return CTMPlant.load(output)


def ppo_config(args, model_dir, run, seed, previous_policy=None):
    cfg = merge_configs(load_config(str(resolve(args.config))), load_config(str(ROOT / "configs/env_ctm.yaml")))
    cfg["project_root"] = str(ROOT)
    cfg["env"].update(ensemble_dir=str(model_dir), density_stats_from=str(resolve(args.store) / "metadata.json"), seed=seed)
    cfg["training"].update(seed=seed, total_timesteps=args.steps, torch_threads=args.torch_threads)
    cfg["output"]["run_dir"] = str(run)
    if previous_policy:
        cfg["training"]["init_policy"] = str(previous_policy)
    return cfg


def train_round(args, cfg, run, out):
    if (run / "complete.json").exists():
        if sha(run / "final_model.zip") != json.loads((run / "complete.json").read_text())["policy_sha256"]:
            raise RuntimeError(f"Completed policy changed: {run}")
        return
    from rl.train_ppo import latest_checkpoint
    if run.exists() and latest_checkpoint(run, "surrogate") is not None:
        cfg["training"].pop("init_policy", None)
        cfg["training"]["resume"] = True
    run.mkdir(parents=True, exist_ok=True)
    config_file = run.parent / f"{run.name}_request.yaml"
    config_file.write_text(yaml.safe_dump(cfg, sort_keys=False))
    log = run / "train.log"
    def launch():
        with log.open("a") as f:
            subprocess.run([sys.executable, "-m", "rl.train_ppo", "--config", str(config_file)],
                           cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
                           stdout=f, stderr=subprocess.STDOUT, check=True)
    print(f"Training {run.name}; log: {log}", flush=True)
    timed(out, f"ppo:{run.parent.name}/{run.name}", launch)
    atomic_json(run / "complete.json", {"policy_sha256": sha(run / "final_model.zip"),
                "requested_steps": args.steps, "actual_steps": policy_steps(run / "final_model.zip")})


def sumo_config(args, norm, directory):
    return sumo_env_config(ROOT, str(resolve(args.config)), "configs/env_sumo.yaml",
        network_dir=str(directory), extra={"density_mean": norm.density_mean,
        "density_std": norm.density_std, "density_stats_from": str(resolve(args.store) / "metadata.json")})


def train_seed(args, seed, out):
    from surrogate.ctm import CTMPlant
    directory = out / f"seed_{seed}"
    directory.mkdir(exist_ok=True)
    if (directory / "complete.json").exists():
        state = json.loads((directory / "complete.json").read_text())
        if sha(directory / "policy.zip") != state["policy_sha256"]:
            raise RuntimeError(f"Selected policy changed: {directory}")
        return state
    store_dir = directory / "store"
    store = (RolloutStore(store_dir) if (store_dir / "index.json").exists()
             else RolloutStore(resolve(args.store)).fork(store_dir))
    base_count = len(RolloutStore(resolve(args.store)))
    model_dir = out / "calibration"
    initial_model = CTMPlant.load(model_dir)
    norm = initial_model.norm  # fixed round-0 observation normalization throughout adaptation
    profiles = load_set("val", ROOT)
    ledger_name = f"ctm_{hashlib.sha256(str(out).encode()).hexdigest()[:10]}_s{seed}"
    ledger = Ledger(ledger_name, ROOT)
    rounds_path = directory / "rounds.json"
    rows = json.loads(rounds_path.read_text()) if rounds_path.exists() else []
    if [r["round"] for r in rows] != list(range(1, len(rows) + 1)):
        raise RuntimeError("Incomplete/noncontiguous recorded CTM rounds")
    previous_policy = None
    best_return, bad_rounds = -np.inf, 0
    if rows:
        for r in rows:
            if sha(r["selected_path"]) != r["policy_sha256"] or sha(Path(r["model_after"]) / "manifest.json") != r["model_sha256"]:
                raise RuntimeError("A completed CTM round is missing or has changed")
        model_dir = Path(rows[-1]["model_after"])
        previous_policy = Path(rows[-1]["selected_path"])
        best_return = max(r["sumo_dev_return"] for r in rows)
        bad_rounds = rows[-1]["bad_rounds"]
    for round_id in range(len(rows) + 1, args.rounds + 1):
        if bad_rounds >= args.stop_patience:
            break
        print(f"CTM seed {seed}: round {round_id}/{args.rounds}", flush=True)
        run = directory / f"ppo_r{round_id}"
        cfg = ppo_config(args, model_dir, run, seed + 100 * (round_id - 1), previous_policy)
        train_round(args, cfg, run, out)
        top = rank_checkpoints(run, args.top_k)
        rollout_dir = directory / f"rollouts_r{round_id}"
        result = timed(out, f"sumo_dev:s{seed}/r{round_id}", lambda: evaluate_on_profiles(
            [c["path"] for c in top], profiles, sumo_config(args, norm, directory / "network"),
            directory / f"dev_r{round_id}.jsonl", workers=args.workers, purpose="aggregation",
            study=ledger_name, round_index=round_id, save_rollouts_dir=rollout_dir,
            project_root=ROOT, network_root=str(directory / "network")))
        stats = result["summary"]["policies"]
        for c in top:
            c.update(sumo_dev_return=stats[c["path"]]["mean"], n_catastrophic=stats[c["path"]]["n_catastrophic"])
        feasible = [c for c in top if c["n_catastrophic"] == 0] or top
        chosen = max(feasible, key=lambda c: c["sumo_dev_return"])
        selected_path = directory / f"selected_r{round_id}.zip"
        shutil.copy2(chosen["path"], selected_path)
        if round_id == 1:
            shutil.copy2(top[0]["path"], directory / "zero_shot.zip")
        model_after = model_dir
        if not args.no_adaptation:
            additions = []
            for r in result["results"]:
                meta = dict(r["meta"])
                meta["round"] = round_id
                meta["controller"] = {"type": "policy", "round": round_id}
                additions.append((r["path"], meta))
            store.append_round(additions)  # idempotent file registration on resume
            model_after = directory / f"ctm_r{round_id}"
            calibrate_model(args, store.root, model_after, previous=model_dir)
        improvement = chosen["sumo_dev_return"] - best_return
        bad_rounds = bad_rounds + 1 if np.isfinite(best_return) and improvement < args.stop_delta else 0
        best_return = max(best_return, chosen["sumo_dev_return"])
        rows.append({"round": round_id, "selected_path": str(selected_path), "policy_sha256": sha(selected_path),
            "ppo_steps_requested": args.steps, "ppo_steps_actual": policy_steps(run / "final_model.zip"),
            "sumo_dev_return": chosen["sumo_dev_return"], "top": top, "model_before": str(model_dir),
            "model_after": str(model_after), "model_sha256": sha(model_after / "manifest.json"),
            "dataset_episodes": base_count, "development_sumo_episodes": ledger.budget(),
            "cumulative_sumo_episodes": base_count + ledger.budget(), "bad_rounds": bad_rounds})
        atomic_json(rounds_path, rows)
        model_dir, previous_policy = model_after, selected_path
    best = max(rows, key=lambda r: r["sumo_dev_return"])
    shutil.copy2(best["selected_path"], directory / "policy.zip")
    state = {"seed": seed, "selected_round": best["round"], "completed_rounds": len(rows),
             "sumo_dev_return": best["sumo_dev_return"], "policy": str(directory / "policy.zip"),
             "policy_sha256": sha(directory / "policy.zip"), "ledger": str(ledger.path),
             "training_sumo_episodes": base_count + ledger.budget(), "dataset_episodes": base_count,
             "ppo_steps_actual": sum(r["ppo_steps_actual"] for r in rows),
             "normalization": norm.to_dict(), "adaptation": not args.no_adaptation,
             "selected_policy_training_model": best["model_before"],
             "selected_policy_training_variant": CTMPlant.load(best["model_before"]).manifest["variant"]}
    atomic_json(directory / "complete.json", state)
    return state


def evaluate(args, out):
    from surrogate.deeponet import PlantNormalisation
    for seed in args.seeds:
        directory = out / f"seed_{seed}"
        state = json.loads((directory / "complete.json").read_text())
        if sha(state["policy"]) != state["policy_sha256"]:
            raise RuntimeError("Policy changed after development selection")
        norm = PlantNormalisation.from_dict(state["normalization"])
        for name in ("test", "ood"):
            print(f"Frozen SUMO evaluation: seed {seed}, {name}", flush=True)
            timed(out, f"final_eval:s{seed}/{name}", lambda: evaluate_on_profiles(
                [state["policy"]], load_set(name, ROOT), sumo_config(args, norm, directory / "network_final"),
                directory / f"{name}.jsonl", workers=args.workers, purpose=f"eval_{name}",
                study=f"ctm_final_{hashlib.sha256(str(out).encode()).hexdigest()[:10]}_s{seed}",
                project_root=ROOT, network_root=str(directory / "network_final"),
                labels={state["policy"]: "CTM-PPO"}))


def checked_final_rows(directory, state, name):
    """Read only complete, unchanged evaluations with every expected episode."""
    output = directory / f"{name}.jsonl"
    marker = json.loads(output.with_suffix(".request.json").read_text())
    if (marker.get("status") != "complete" or sha(output) != marker.get("output_sha256") or
        sha(output.with_suffix(".summary.json")) != marker.get("summary_sha256")):
        raise RuntimeError(f"Incomplete or modified final evaluation: {output}")
    if sha(state["policy"]) != state["policy_sha256"]:
        raise RuntimeError("Policy changed after development selection")
    data = [json.loads(line) for line in output.read_text().splitlines() if line.strip()]
    expected = [(state["policy"], p.set_name, p.index, seed) for p in load_set(name, ROOT)
                for seed in (p.sumo_seeds or [10000 + p.index])]
    actual = [(r["policy"], r["profile_set"], r["profile_index"], r["sumo_seed"]) for r in data]
    if actual != expected or any(r["purpose"] != f"eval_{name}" for r in data):
        raise RuntimeError(f"Final evaluation episode inventory differs: {output}")
    return data


def report(args, out):
    per_seed = []
    for seed in args.seeds:
        directory = out / f"seed_{seed}"
        row = json.loads((directory / "complete.json").read_text())
        for name in ("test", "ood"):
            data = checked_final_rows(directory, row, name)
            row[name] = {"n": len(data), **{key: float(np.mean([r[key] for r in data])) for key in
                         ("tts_veh_h", "mean_queue", "max_queue", "breakdown") if all(key in r for r in data)}}
        per_seed.append(row)
    aggregate = {}
    for name in ("test", "ood"):
        values = [r[name]["tts_veh_h"] for r in per_seed]
        aggregate[name] = {"tts_mean": float(np.mean(values)),
                           "tts_sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None}
    events = [json.loads(line) for line in (out / "timing.jsonl").read_text().splitlines()]
    finished = {e["id"] for e in events if e["event"] in ("complete", "failed")}
    incomplete = [e for e in events if e["event"] == "start" and e["id"] not in finished]
    total_recorded = sum(e.get("wall_s", 0) for e in events if not e["operation"].startswith("final_eval:"))
    shared_calibration = sum(e.get("wall_s", 0) for e in events if e["operation"] == "calibrate:calibration")
    for row in per_seed:
        seed = row["seed"]
        prefixes = (f"ppo:seed_{seed}/", f"calibrate:seed_{seed}/", f"sumo_dev:s{seed}/")
        row["recorded_pipeline_wall_s_including_shared_calibration"] = shared_calibration + sum(
            e.get("wall_s", 0) for e in events if e["operation"].startswith(prefixes))
    summary = {"method": "CTM-PPO", "per_seed": per_seed, "aggregate": aggregate,
        "recorded_pipeline_wall_s_excluding_final_eval": total_recorded,
        "unmeasured_interrupted_operations": incomplete,
        "reused_data_generation_wall_s": None,
        "cost_note": "Shared calibration counted once. Includes recorded failed attempts. Reused data generation and unmeasured interruption overhead are excluded from recorded time; it is not total summed compute.",
        "scope": "Single-lane M14, selected on development profiles; final SUMO ID/OOD evaluation."}
    atomic_json(out / "summary.json", summary)
    lines = ["# Calibrated CTM-PPO", "", "TTS in vehicle-hours; sample SD across policy seeds.", "",
             "| Split | Mean TTS | Sample SD |", "|---|---:|---:|"]
    for name, stat in aggregate.items():
        sd = "n/a (one seed)" if stat["tts_sample_sd"] is None else f"{stat['tts_sample_sd']:.3f}"
        lines.append(f"| {name} | {stat['tts_mean']:.3f} | {sd} |")
    lines += ["", "Training SUMO episodes (including reused round-0 data): " + ", ".join(
        f"seed {r['seed']}: {r['training_sumo_episodes']}" for r in per_seed), "", summary["cost_note"]]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def smoke(args):
    """Tiny synthetic calibration, PPO, and one live SUMO transfer episode."""
    from surrogate.ctm import CTMPlant
    from surrogate.deeponet import PlantNormalisation
    from surrogate.calibrate_ctm import calibrate
    out = resolve(args.out) / f"smoke_{time.time_ns()}"
    out.mkdir(parents=True)
    scenario = load_config(str(ROOT / "configs/scenario.yaml"))
    plant = CTMPlant.from_scenario(scenario, norm=PlantNormalisation(15., 15.))
    store = RolloutStore(out / "data")
    for i, (demand, ramp) in enumerate(((1000, 100), (1800, 400), (1200, 200), (2000, 600))):
        d = np.full((1, plant.K), demand); r = np.full((1, plant.K), ramp)
        density, q = plant.rollout(d, r)
        arrays = {"density": density[0].T, "mainline_demand": d[0], "ramp_inflow_vph": r[0],
                  "outflow_vph": q[0], "ramp_queue": np.zeros(plant.K), "ramp_arrival": r[0],
                  "x_grid": plant.x_grid, "t_grid": np.arange(plant.K) * plant.dt}
        meta = {"round": 0, "controller": {"type": "synthetic"}, "profile": {"set": "synthetic", "index": i},
                "scenario": scenario, "synthetic": True, "dt_ctrl_s": plant.dt,
                "highway_length_m": plant.L, "ramp_position_m": scenario["network"]["ramp_position_m"]}
        path = store.root / f"synthetic_{i}.npz"
        np.savez_compressed(path, **arrays, meta=json.dumps(meta))
        store.add(path, meta, split="train" if i < 2 else "val" if i == 2 else "test")
    store.save_index(); store.write_split_index()
    cfg = load_config(str(resolve(args.ctm_config)))
    calibrate(store.root, scenario, cfg, out / "calibration", seed=0,
              max_train_files=2, max_val_files=1, n_candidates=2)
    tiny = copy.copy(args)
    tiny.store, tiny.steps, tiny.out = str(store.root), 240, str(out)
    profile_file = out / "dev.json"
    profiles = load_set("val", ROOT)[:1]
    atomic_json(profile_file, {"profiles": [p.to_dict() for p in profiles]})
    run = out / "ppo"
    pcfg = ppo_config(tiny, out / "calibration", run, 0)
    pcfg["env"].update(n_envs=2, profiles={"set": str(profile_file)})
    pcfg["ppo"].update(n_steps=120, batch_size=60, n_epochs=1,
                       policy_kwargs={"net_arch": {"pi": [32], "vf": [32]}, "activation_fn": "tanh"})
    pcfg["training"].update(eval_freq=240, eval_profiles=str(profile_file))
    train_round(tiny, pcfg, run, out)
    model = CTMPlant.load(out / "calibration")
    result = evaluate_on_profiles([str(run / "final_model.zip")], profiles,
        sumo_config(tiny, model.norm, out / "network"), out / "sumo.jsonl", seeds=[10000], workers=1,
        purpose="eval_val", study=f"ctm_smoke_{time.time_ns()}", project_root=ROOT,
        network_root=str(out / "network"))
    atomic_json(out / "smoke.json", {"status": "passed", "scientific_result": False,
        "ppo_steps": 240, "sumo_episodes": result["summary"]["n_episodes"]})
    print(f"CTM smoke passed. Synthetic fit and tiny PPO are integration checks only: {out}")


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("all", "calibrate", "train", "evaluate", "report", "smoke"), default="all")
    ap.add_argument("--store", default="data/round0")
    ap.add_argument("--out", default="runs/ctm_baseline")
    ap.add_argument("--config", default="configs/ppo.yaml")
    ap.add_argument("--ctm-config", default="configs/ctm.yaml")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--calibration-seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--torch-threads", type=int, default=2)
    ap.add_argument("--steps", type=int, default=300000, help="PPO steps per adaptation round")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--stop-delta", type=float, default=2.)
    ap.add_argument("--stop-patience", type=int, default=2)
    ap.add_argument("--no-adaptation", action="store_true", help="Frozen-calibration ablation; use a separate --out")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--recover-lock", action="store_true", help="Recover a foreign-runtime lock only after stopping the old runtime")
    return ap


def main():
    args = parser().parse_args()
    if min(args.workers, args.torch_threads, args.steps, args.rounds, args.top_k, args.stop_patience) < 1:
        raise ValueError("Worker counts, budgets and patience must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Policy seeds must be unique")
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "smoke":
        smoke(args)
        return
    with run_lock(out, args.recover_lock):
        prepare_request(out, study_request(args), args.resume)
        if args.resume:
            os.environ["M14_RECOVER_INTERRUPTED"] = "1"
        if args.stage in ("all", "calibrate"):
            calibrate_model(args, resolve(args.store), out / "calibration")
        if args.stage in ("all", "train"):
            for seed in args.seeds:
                train_seed(args, seed, out)
        if args.stage in ("all", "evaluate"):
            evaluate(args, out)
        if args.stage in ("all", "report"):
            report(args, out)


if __name__ == "__main__":
    main()
