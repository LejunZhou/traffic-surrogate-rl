"""Separate, fixed-CTM PPO budget extension of a completed calibrated baseline.

Warm-starts development-selected policies, preserves the parent study, and
selects among three new checkpoints plus the parent on development profiles.
Final test/OOD outcomes never enter training or checkpoint selection.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import sys

import run_ctm_baseline as base
from surrogate.deeponet import PlantNormalisation
from utils.ledger import Ledger


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def choose(candidates, policy_stats):
    scored = [{**c, **policy_stats[c["path"]]} for c in candidates]
    feasible = [c for c in scored if c["n_catastrophic"] == 0] or scored
    # Parent is first, so an exact development tie retains the existing policy.
    return max(feasible, key=lambda c: c["mean"]), scored


def request(args, parent, cost):
    original = read(parent / "request.json")
    source = base.source_hashes()
    if source != original["source"]:
        raise ValueError("Parent training source has changed")
    dependencies = {}
    for path, digest in original["dependencies"].items():
        if base.sha(path) != digest:
            raise ValueError(f"Parent configuration/store metadata changed: {path}")
        dependencies[path] = digest
    audit = read(base.resolve(args.parent_audit))
    parents = {}
    for seed in args.seeds:
        p = parent / f"seed_{seed}" / "complete.json"
        state = read(p)
        old = next(r for r in audit["per_seed"] if r["seed"] == seed)
        basis = next(r for r in cost["per_seed"] if r["seed"] == seed)
        if (base.sha(state["policy"]) != state["policy_sha256"] or
                old["policy_sha256"] != state["policy_sha256"] or
                old["training_sumo_episodes"] != state["training_sumo_episodes"]):
            raise ValueError("Parent policy or episode cost differs from audited baseline")
        model = Path(state["selected_policy_training_model"])
        if base.sha(model / "manifest.json") != read(model / "complete.json")["manifest_sha256"]:
            raise ValueError("Parent CTM manifest changed")
        for q in (p, Path(state["policy"]), model / "manifest.json", model / "complete.json"):
            dependencies[str(q)] = base.sha(q)
        parents[str(seed)] = {"policy_sha256": state["policy_sha256"],
                             "base_compute_s": basis["summed_compute_s"],
                             "base_sumo_episodes": state["training_sumo_episodes"]}
    source["scripts/extend_ctm_ppo.py"] = base.sha(__file__)
    return {"format_version": 1, "parent": str(parent), "seeds": args.seeds,
            "initial_additional_steps": args.steps, "minimum_ppo_wall_s": args.min_ppo_seconds,
            "top_up_steps": args.top_up_steps, "top_k": args.top_k,
            "torch_threads": args.torch_threads, "new_seed_offset": 1000,
            "ctm": "freeze each parent selected policy's training CTM",
            "selection": "SUMO development: original policy plus CTM-ranked top-k new checkpoints",
            "source": source, "dependencies": dependencies, "parents": parents,
            "cost_basis_sha256": base.sha(base.resolve(args.cost_basis)),
            "parent_audit_sha256": base.sha(base.resolve(args.parent_audit)),
            "scope": "Additional-budget experiment requested after original test results; no final outcomes used for selection."}


def train_seed(args, parent, out, seed):
    d = out / f"seed_{seed}"
    d.mkdir(exist_ok=True)
    marker = d / "complete.json"
    if marker.exists():
        state = read(marker)
        if base.sha(state["policy"]) != state["policy_sha256"]:
            raise ValueError("Extended selected policy changed")
        return state
    original = read(parent / f"seed_{seed}/complete.json")
    model_dir = Path(original["selected_policy_training_model"])
    segments = []
    previous = Path(original["policy"])
    segment = 0
    while True:
        run = d / ("ppo_extra" if segment == 0 else f"ppo_extra_{segment + 1}")
        segment_args = copy.copy(args)
        segment_args.steps = args.steps if segment == 0 else args.top_up_steps
        cfg = base.ppo_config(segment_args, model_dir, run, seed + 1000 + segment * 100, previous)
        print(f"EXTEND seed {seed}, segment {segment + 1}: {segment_args.steps:,} PPO steps; fixed {model_dir}", flush=True)
        base.train_round(segment_args, cfg, run, out)
        segments.append(run)
        previous = run / "final_model.zip"
        events = rows(out / "timing.jsonl")
        # Successful segment times count toward the requested hour; failed
        # attempts are additionally charged in cost reporting, not as training.
        successful = sum(e.get("wall_s", 0) for e in events if e["event"] == "complete"
                         and e["operation"].startswith(f"ppo:seed_{seed}/"))
        # On resume, traverse already completed segments before applying the
        # time gate so all trained checkpoints remain in the selection pool.
        next_run = d / f"ppo_extra_{segment + 2}"
        if successful >= args.min_ppo_seconds and not next_run.exists():
            break
        segment += 1
        if segment >= 20:
            raise RuntimeError("Unexpected throughput: stop after 20 segments for inspection")
    candidates = [{"path": original["policy"], "kind": "parent"}]
    ranked = [c for run in segments for c in base.rank_checkpoints(run, args.top_k)]
    ranked.sort(key=lambda c: (-c["ctm_dev_return"], c["path"]))
    candidates += [{**c, "kind": "extended"} for c in ranked[:args.top_k]]
    norm = PlantNormalisation.from_dict(original["normalization"])
    ledger_name = f"ctm_extend_{hashlib.sha256(str(out).encode()).hexdigest()[:10]}_s{seed}"
    ledger = Ledger(ledger_name, base.ROOT)
    result = base.timed(out, f"sumo_dev:s{seed}/extension", lambda: base.evaluate_on_profiles(
        [c["path"] for c in candidates], base.load_set("val", base.ROOT),
        base.sumo_config(args, norm, d / "network"), d / "development.jsonl",
        workers=args.workers, purpose="eval_val", study=ledger_name,
        round_index=4, project_root=base.ROOT, network_root=str(d / "network")))
    best, scored = choose(candidates, result["summary"]["policies"])
    shutil.copy2(best["path"], d / "policy.zip")
    state = {"seed": seed, "policy": str(d / "policy.zip"),
             "policy_sha256": base.sha(d / "policy.zip"),
             "parent_policy_sha256": original["policy_sha256"],
             "selected_kind": best["kind"], "selected_source": best["path"],
             "sumo_dev_return": best["mean"], "candidates": scored,
             "normalization": original["normalization"], "ledger": str(ledger.path),
             "selected_policy_training_model": str(model_dir),
             "selected_policy_training_variant": original["selected_policy_training_variant"],
             "parent_training_sumo_episodes": original["training_sumo_episodes"],
             "additional_sumo_episodes": ledger.budget(),
             "training_sumo_episodes": original["training_sumo_episodes"] + ledger.budget(),
             "ppo_segments": [str(r) for r in segments],
             "additional_ppo_steps_actual": sum(base.policy_steps(r / "final_model.zip") for r in segments),
             "total_ppo_steps_actual": original["ppo_steps_actual"] + sum(base.policy_steps(r / "final_model.zip") for r in segments)}
    base.atomic_json(marker, state)
    print(f"SELECTED seed {seed}: {best['kind']}, development return {best['mean']:.4f}", flush=True)
    return state


def report(args, out, cost):
    events = rows(out / "timing.jsonl")
    ended = {e["id"] for e in events if e["event"] in ("complete", "failed")}
    unfinished = [e for e in events if e["event"] == "start" and e["id"] not in ended]
    per_seed = []
    for seed in args.seeds:
        d = out / f"seed_{seed}"
        state = read(d / "complete.json")
        state["additional_ppo_wall_s"] = sum(e.get("wall_s", 0) for e in events
                                             if e["operation"].startswith(f"ppo:seed_{seed}/"))
        charged = [r for r in rows(state["ledger"]) if r["purpose"] not in ("eval_test", "eval_ood")]
        if len(charged) != state["additional_sumo_episodes"]:
            raise ValueError("Development ledger count changed")
        state["additional_development_summed_s"] = sum(r["wall_s"] for r in charged)
        basis = next(r for r in cost["per_seed"] if r["seed"] == seed)
        state["summed_compute_h"] = None if unfinished else (
            basis["summed_compute_s"] + state["additional_ppo_wall_s"] +
            state["additional_development_summed_s"]) / 3600
        for split in ("test", "ood"):
            data = base.checked_final_rows(d, state, split)
            state[split] = {"n": len(data), **{k: statistics.mean(r[k] for r in data)
                for k in ("tts_veh_h", "episode_queue_mean", "episode_queue_max")}}
        per_seed.append(state)
    aggregate = {s: {k: {"mean": statistics.mean(r[s][k] for r in per_seed),
                         "sample_sd": statistics.stdev(r[s][k] for r in per_seed) if len(per_seed) > 1 else None}
                    for k in ("tts_veh_h", "episode_queue_mean", "episode_queue_max")}
                 for s in ("test", "ood")}
    summary = {"method": "CTM-PPO additional-budget", "per_seed": per_seed,
               "aggregate": aggregate, "unmeasured_interrupted_operations": unfinished,
               "scope": "Separate PPO-only extension; original baseline retained. Final evaluation excluded from training cost."}
    base.atomic_json(out / "summary.json", summary)
    lines = ["# CTM-PPO additional-budget study", "", "| Split | TTS mean | Sample SD |", "|---|---:|---:|"]
    for split in ("test", "ood"):
        a = aggregate[split]["tts_veh_h"]
        lines.append(f"| {split} | {a['mean']:.3f} | {a['sample_sd']} |")
    lines += ["", *[f"Seed {r['seed']}: selected {r['selected_kind']}; additional PPO {r['additional_ppo_wall_s']/60:.2f} min; "
                       f"training SUMO episodes {r['training_sumo_episodes']}; summed compute {r['summed_compute_h']} h"
                       for r in per_seed]]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", default="runs/ctm_baseline")
    p.add_argument("--out", default="runs/ctm_ppo_extended_1700k")
    p.add_argument("--stage", choices=("all", "train", "evaluate", "report"), default="all")
    p.add_argument("--cost-basis", default="ctm_extension_inputs/compute_accounting.json")
    p.add_argument("--parent-audit", default="ctm_extension_inputs/verified_table2.json")
    p.add_argument("--config", default="configs/ppo.yaml")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=1700000)
    p.add_argument("--min-ppo-seconds", type=float, default=3600.)
    p.add_argument("--top-up-steps", type=int, default=240000)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--torch-threads", type=int, default=2)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--recover-lock", action="store_true")
    return p


def main():
    args = parser().parse_args()
    if len(set(args.seeds)) != len(args.seeds) or min(args.steps, args.top_up_steps, args.top_k, args.workers, args.torch_threads) < 1 or args.min_ppo_seconds < 0:
        raise ValueError("Unique seeds and positive budgets required")
    if os.environ.get("SCENARIO_OVERLAY"):
        raise ValueError("Scenario overlays are forbidden")
    parent, out = base.resolve(args.parent), base.resolve(args.out)
    if parent == out or parent in out.parents or out in parent.parents:
        raise ValueError("Extension must be a separate sibling study")
    original = read(parent / "request.json")
    args.store = original["store"]
    if args.config != "configs/ppo.yaml" or args.torch_threads != original["torch_threads"]:
        raise ValueError("Keep parent PPO configuration and thread count")
    cost = read(base.resolve(args.cost_basis))
    out.mkdir(parents=True, exist_ok=True)
    with base.run_lock(out, args.recover_lock):
        base.prepare_request(out, request(args, parent, cost), args.resume)
        if args.resume:
            os.environ["M14_RECOVER_INTERRUPTED"] = "1"
        if args.stage in ("all", "train"):
            for seed in args.seeds:
                train_seed(args, parent, out, seed)
        if args.stage in ("all", "evaluate"):
            base.evaluate(args, out)
        if args.stage in ("all", "report"):
            report(args, out, cost)


if __name__ == "__main__":
    main()
