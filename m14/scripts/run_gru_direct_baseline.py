"""
GRU-direct surrogate baseline: the M14 surrogate-PPO pipeline with the DeepONet trunk removed.

The surrogate is the DeepONet's causal GRU branch with an MLP read-out straight to the 19 detector densities and
the exit flow (configs/gru_direct.yaml). Everything else is the DeepONet study: the same round-0 SUMO store
(reused, not regenerated), 5 bootstrap members, loss and optimiser, the same aggregation loop (PPO in the
surrogate, SUMO validation of the top checkpoints, fine-tuning on the new trajectories, stop rule), the same
PPO settings and policy seeds, and the same frozen ID/OOD SUMO evaluation.

Stages (each reuses or resumes completed outputs):
  train     5 members on the round-0 store -> runs/gru_direct/round0 (+ val/test accuracy reports)
  ppo       aggregation loop per policy seed -> runs/aggregation/gru_direct_s<seed>/
  evaluate  validation-selected policy of each seed on the test (ID) and OOD sets in SUMO
  report    Tables I/II rows (mean ± sd over seeds) -> runs/study/gru_direct/summary.{json,md}, table2_row.tex;
            with --reference <finished M14 study>, the DeepONet-PPO, SUMO-PPO and PI-ALINEA rows of the same seeds
            and paired TTS reductions on identical episodes
  all       train, ppo, evaluate, report
  smoke     the whole path in a disposable copy with tiny budgets (integration check, not a result)

Example: python scripts/run_gru_direct_baseline.py --stage all --store data/round0 --seeds 0 1 2 --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for sub in ("src", "scripts"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

from build_arms_manifest import _ensemble_runtime  # noqa: E402
from build_paper_tables import (TABLE1_METRICS, _mean_sd, _pairs, _pm, loop_cost, seed_reduction,  # noqa: E402
                                select_point, table1, traffic_metrics)

CONFIG = "configs/gru_direct.yaml"
ENSEMBLE = "runs/gru_direct/round0"
PREFIX = "gru_direct"
OUT = "runs/study/gru_direct"
LABEL = "GRU-direct-PPO"
SET_LABEL = {"test": "ID", "ood": "OOD", "val": "val"}
# rows of the finished M14 study shown next to the baseline: (label, arm name, how the point is chosen)
REFERENCE_ROWS = [("PI-ALINEA", "PI-ALINEA", "only"), ("SUMO-PPO", "B direct SUMO PPO", "budget_selected"),
                  ("Surrogate-PPO (DeepONet)", "A1 aggregation", "validation_selected")]


def runtime_env() -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    env["PROFILE_SETS_DIR"] = str(ROOT / "configs/profiles")
    env.pop("SCENARIO_OVERLAY", None)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env.setdefault("MPLBACKEND", "Agg")
    return env


def execute(args: list, log: Path | None = None) -> None:
    """Run a child Python command from ROOT; stream it, or append it to `log` (parallel seeds)."""
    cmd = [sys.executable, "-u", *map(str, args)]
    line = "$ " + shlex.join(cmd)
    start = time.monotonic()
    if log is None:
        print("\n" + line, flush=True)
        code = subprocess.run(cmd, cwd=ROOT, env=runtime_env()).returncode
    else:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as f:
            f.write(f"\n[{datetime.now(timezone.utc).isoformat()}] {line}\n"); f.flush()
            code = subprocess.run(cmd, cwd=ROOT, env=runtime_env(), stdout=f, stderr=subprocess.STDOUT).returncode
    (ROOT / "runs").mkdir(exist_ok=True)
    with (ROOT / "runs/commands.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"command": cmd, "status": "completed" if code == 0 else "failed",
                            "elapsed_s": time.monotonic() - start}) + "\n")
    if code:
        raise subprocess.CalledProcessError(code, cmd)


def resolve(path) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else ROOT / p


def check_store(store: Path) -> Path:
    for name in ("index.json", "split_index.json", "metadata.json"):
        if not (store / name).is_file():
            raise FileNotFoundError(f"{store / name} missing: --store must be the finished M14 round-0 store")
    entries = json.loads((store / "index.json").read_text())["entries"]
    if not entries or any(int(e.get("round", 0)) != 0 for e in entries):
        raise ValueError("--store must be the original round-0 store, not an aggregation store")
    return store


def _round0_count(store: Path) -> int:
    return sum(int(e.get("round", 0)) == 0 for e in json.loads((store / "index.json").read_text())["entries"])


def study_dir(seed: int) -> Path:
    return ROOT / f"runs/aggregation/{PREFIX}_s{seed}"


def final_ensemble(seed: int) -> Path:
    rounds = json.loads((study_dir(seed) / "rounds.json").read_text())
    return resolve(rounds[-1]["ensemble_after"])


# ---------------------------------------------------------------- stages
def stage_train(args) -> None:
    from train_ensemble import train_ensemble

    store = check_store(resolve(args.store))
    ensemble = ROOT / ENSEMBLE
    train_ensemble(CONFIG, ensemble, args.members, store_dir=str(store), parallel=min(args.workers, args.members),
                   max_train_files=args.max_train_files)
    for split in ("val", "test"):
        if not (ensemble / f"eval_{split}_rows.jsonl").exists():
            execute(["scripts/eval_surrogate_regimes.py", "--ensemble", ENSEMBLE, "--store", store, "--split", split])


def _loop_command(args, seed: int) -> list:
    cmd = ["scripts/run_aggregation_loop.py", "--study", f"{PREFIX}_s{seed}", "--seed", seed,
           "--ensemble", ENSEMBLE, "--store", resolve(args.store), "--surrogate-config", CONFIG,
           "--rounds", args.rounds, "--steps-per-round", args.steps, "--top-k", args.top_k, "--workers", args.workers,
           "--stop-delta", "2", "--stop-patience", "2", "--resume"]
    if args.recover_interrupted:
        cmd.append("--recover-interrupted")
    if args.finetune_epochs:
        cmd += ["--finetune-epochs", args.finetune_epochs]
    for s in args.ppo_set:
        cmd += ["--set", s]
    return cmd


def stage_ppo(args) -> None:
    check_store(resolve(args.store))
    if not (ROOT / ENSEMBLE / "manifest.json").is_file():
        raise RuntimeError(f"{ENSEMBLE}/manifest.json missing: run --stage train first")
    if not args.parallel_seeds or len(args.seeds) == 1:
        for seed in args.seeds:
            execute(_loop_command(args, seed))
        return
    failures = {}

    def branch(seed):
        log = ROOT / f"runs/logs/{PREFIX}_s{seed}.log"
        try:
            execute(_loop_command(args, seed), log)
            print(f"[{PREFIX}] seed {seed} finished (log {log.relative_to(ROOT)})", flush=True)
        except subprocess.CalledProcessError as exc:
            failures[seed] = f"exit {exc.returncode}; see {log.relative_to(ROOT)}"

    threads = [threading.Thread(target=branch, args=(s,)) for s in args.seeds]
    for s, t in zip(args.seeds, threads):
        print(f"[{PREFIX}] seed {s}: aggregation loop (log runs/logs/{PREFIX}_s{s}.log)", flush=True)
        t.start()
    for t in threads:
        t.join()
    if failures:
        raise RuntimeError("seed runs failed: " + "; ".join(f"seed {k}: {v}" for k, v in failures.items()))


def eval_path(seed: int, set_name: str) -> Path:
    return ROOT / OUT / "eval" / f"A1_s{seed}_{set_name}.jsonl"


def stage_evaluate(args) -> None:
    from rl.profile_eval import evaluate_on_profiles, load_set, print_summary, sumo_env_config

    if args.recover_interrupted:
        os.environ["M14_RECOVER_INTERRUPTED"] = "1"
    for seed in args.seeds:
        if not (study_dir(seed) / "study.json").is_file():
            raise RuntimeError(f"{study_dir(seed).relative_to(ROOT)}/study.json missing: run --stage ppo first")
        policy = str(study_dir(seed) / "A1_final.zip")
        for set_name in args.sets:
            # observation density statistics of the ensemble the policy was trained against (= round-0 statistics)
            env_cfg = sumo_env_config(ROOT, network_dir=f"data/networks/{PREFIX}_final_{set_name}",
                                      extra={"ensemble_dir": str(ROOT / ENSEMBLE), "observation": {"lookahead_steps": 0}})
            res = evaluate_on_profiles([policy], load_set(set_name, ROOT), env_cfg, eval_path(seed, set_name),
                                       workers=args.workers, purpose=f"eval_{set_name}", study=f"{PREFIX}_final",
                                       project_root=ROOT, network_root=str(ROOT / f"data/networks/{PREFIX}_final_{set_name}"),
                                       labels={policy: f"{LABEL} s{seed}"}, quiet=True)
            print_summary(res["summary"], f"{LABEL} seed {seed} on {set_name} ({res['summary']['wall_s']:.0f} s)")


def _jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _ledger_runtime(path: Path, upto_round: int | None = None) -> float:
    """SUMO wall time of a ledger's charged rows (final ID/OOD evaluation excluded)."""
    if not path.exists():
        return 0.0
    return sum(float(r.get("wall_s", 0.0)) for r in _jsonl(path)
               if r["purpose"] not in ("eval_test", "eval_ood") and (upto_round is None or int(r["round"]) <= upto_round))


def loop_cost_own(seed: int, round0_runtime: float) -> tuple[int, float]:
    """The arms-manifest accounting of the DeepONet loop: round-0 data, member training, every round's PPO process,
    fine-tuned ensembles and SUMO validation episodes (the whole loop is charged, not only up to the selected round)."""
    rounds = json.loads((study_dir(seed) / "rounds.json").read_text())
    runtime = round0_runtime + _ensemble_runtime(ROOT / ENSEMBLE)
    seen = {(ROOT / ENSEMBLE).resolve()}
    for row in rounds:
        runtime += float(row["ppo_wall_s"])
        after = resolve(row["ensemble_after"]).resolve()
        if after not in seen:
            runtime += _ensemble_runtime(after)
            seen.add(after)
    runtime += _ledger_runtime(ROOT / f"runs/ledger/{PREFIX}_s{seed}.jsonl")
    return int(rounds[-1]["cumulative_ee"]), runtime


def _reference_path(reference: Path, path: str) -> Path:
    """A path recorded in the reference study (absolute on its machine, or relative to its root)."""
    p = Path(path)
    if not p.is_absolute():
        return reference / p
    if p.exists():
        return p
    parts = p.parts
    return reference.joinpath(*parts[parts.index("runs"):]) if "runs" in parts else p


def stage_report(args) -> None:
    sets = tuple(args.sets)
    seeds = sorted(args.seeds)
    out = ROOT / OUT
    out.mkdir(parents=True, exist_ok=True)
    reference = resolve(args.reference) if args.reference else None
    round0_runtime = 0.0
    if reference is not None:
        round0_runtime = sum(_ledger_runtime(reference / f"runs/ledger/{s}.jsonl") for s in ("m14_round0", "m14_e0"))

    from utils.config import load_config
    inherited_fit = float(load_config(str(ROOT / CONFIG)).get("output", {}).get("initial_calibration_s", 0.0))
    round0_runtime += inherited_fit

    # Table I: the round-0 ensemble and each seed's final (fine-tuned) ensemble on the round-0 val/test splits
    for ensemble, store in [(ROOT / ENSEMBLE, resolve(args.store))] + [(final_ensemble(s), study_dir(s) / "store") for s in seeds]:
        for split in ("val", "test"):
            if not (ensemble / f"eval_{split}_rows.jsonl").exists():
                execute(["scripts/eval_surrogate_regimes.py", "--ensemble", ensemble, "--store", store, "--split", split])
    t1_round0 = table1(ROOT / ENSEMBLE)
    t1_seeds = [table1(final_ensemble(s)) for s in seeds]
    t1_final = {split: {key: _mean_sd([t["splits"][split][key] for t in t1_seeds]) for _, key, _ in TABLE1_METRICS}
                for split in ("val", "test")}

    # Table II rows: per seed, then mean ± sd over seeds
    per_seed, episodes = {}, {}
    for seed in seeds:
        study = json.loads((study_dir(seed) / "study.json").read_text())
        ee, runtime = loop_cost_own(seed, round0_runtime)
        row = {"sumo_episodes": ee, "compute_h": runtime / 3600.0, "selected_round": study["A1_round"],
               "rounds_run": study["rounds"], "best_sumo_val": study["best_sumo_val"]}
        for set_name in sets:
            rows = _jsonl(eval_path(seed, set_name))
            episodes[(LABEL, seed, set_name)] = rows
            row[set_name] = traffic_metrics(rows)
        per_seed[seed] = row
    rows = {LABEL: _summarise([per_seed[s] for s in seeds], sets)}

    head, ref_note = {}, None
    if reference is not None:
        manifest = json.loads((reference / "runs/study/m14/arms.json").read_text())
        arms = {arm["name"]: arm for arm in manifest["arms"]}
        for label, name, how in REFERENCE_ROWS:
            if name not in arms:
                print(f"[report] reference arm {name!r} missing, skipped", flush=True)
                continue
            seed_rows = []
            for seed in seeds:
                point = select_point(arms[name], how, seed)
                ee, runtime = loop_cost(arms[name], seed) if name == "A1 aggregation" else (int(point["ee"]), float(point["accounted_runtime_s"]))
                r = {"sumo_episodes": ee, "compute_h": runtime / 3600.0}
                for set_name in sets:
                    data = _jsonl(_reference_path(reference, point[set_name]))
                    episodes[(label, seed, set_name)] = data
                    r[set_name] = traffic_metrics(data)
                seed_rows.append(r)
            rows[label] = _summarise(seed_rows, sets)
            for set_name in sets:
                head[f"{LABEL} vs {label} ({set_name})"] = seed_reduction(
                    [_pairs(episodes[(LABEL, s, set_name)], episodes[(label, s, set_name)]) for s in seeds])
        ref_note = str(reference)
    summary = {"seeds": seeds, "sets": list(sets), "reference": ref_note,
               "table1_round0": t1_round0, "table1_final": t1_final, "table2": rows, "per_seed": per_seed,
               "headline": head,
               "cost_note": (f"SUMO episodes include the {_round0_count(resolve(args.store))} reused round-0 trajectories, "
                             "as for DeepONet-PPO. Compute = "
                             "member training + PPO processes + SUMO validation episodes"
                             + (" + round-0 SUMO time from the reference ledgers." if reference is not None else
                                "; round-0 SUMO time excluded (pass --reference to include it).")
                             + (f" Includes {inherited_fit:.2f} s for the inherited CTM calibration." if inherited_fit else ""))}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    md = _markdown(summary, sets)
    (out / "summary.md").write_text(md, encoding="utf-8")
    (out / "table2_row.tex").write_text(_latex_row(LABEL, rows[LABEL], sets), encoding="utf-8")
    print(md, flush=True)
    print(f"written: {out / 'summary.md'}, summary.json, table2_row.tex", flush=True)


def _summarise(seed_rows: list[dict], sets) -> dict:
    r = {"sumo_episodes": _mean_sd([x["sumo_episodes"] for x in seed_rows]),
         "compute_h": _mean_sd([x["compute_h"] for x in seed_rows])}
    for set_name in sets:
        r[set_name] = {m: _mean_sd([x[set_name][m] for x in seed_rows])
                       for m in ("tts", "mean_queue", "max_queue", "completed_trips", "breakdown_rate")}
    return r


def _markdown(summary: dict, sets) -> str:
    seeds = summary["seeds"]
    lines = [f"# {LABEL.removesuffix('-PPO')} surrogate baseline, policy seeds {', '.join(map(str, seeds))}", "",
             f"## Table I: prediction accuracy ({LABEL.removesuffix('-PPO')})", "",
             "| Metric | round-0 val | round-0 test | final val (mean ± sd) | final test (mean ± sd) |", "|---|---|---|---|---|"]
    t0, tf = summary["table1_round0"]["splits"], summary["table1_final"]
    for label, key, _ in TABLE1_METRICS:
        lines.append(f"| {label} | {t0['val'][key]:.2f} | {t0['test'][key]:.2f} | {_pm(tf['val'][key])} | {_pm(tf['test'][key])} |")
    cols = " | ".join(f"{SET_LABEL.get(s, s)} TTS | {SET_LABEL.get(s, s)} mean q | {SET_LABEL.get(s, s)} max q" for s in sets)
    lines += ["", "## Table II rows (mean ± sd over policy seeds)", "",
              f"| Method | {cols} | SUMO episodes | compute (h) |", "|---|" + "---|" * (3 * len(sets) + 2)]
    for label, r in summary["table2"].items():
        vals = " | ".join(f"{_pm(r[s]['tts'])} | {_pm(r[s]['mean_queue'])} | {_pm(r[s]['max_queue'])}" for s in sets)
        lines.append(f"| {label} | {vals} | {_pm(r['sumo_episodes'], '.0f')} | {_pm(r['compute_h'], '.1f')} |")
    lines += ["", f"Per seed ({LABEL}): " + "; ".join(
        f"s{s}: round {r['selected_round']} of {r['rounds_run']}, SUMO val {r['best_sumo_val']:.1f}, "
        + ", ".join(f"{SET_LABEL.get(k, k)} TTS {r[k]['tts']:.2f}" for k in sets)
        for s, r in summary["per_seed"].items()), "", summary["cost_note"]]
    if summary["headline"]:
        lines += ["", f"## Paired TTS reductions of {LABEL} (identical profile × SUMO-seed episodes)", "",
                  f"Positive = {LABEL} has lower TTS. 95 % CI: hierarchical bootstrap (policy seeds, then episodes).", ""]
        for name, h in summary["headline"].items():
            lines.append(f"- {name}: {h['reduction_pct']:+.1f} % [{h['ci95_pct'][0]:+.1f}, {h['ci95_pct'][1]:+.1f}], "
                         f"per seed " + ", ".join(f"{x:+.1f}" for x in h["per_seed_pct"]) + f" %, n = {h['n_pairs']}")
    return "\n".join(lines) + "\n"


def _latex_row(label: str, r: dict, sets) -> str:
    pm = " \\pm "
    cells = [f"${_pm(r[s][m], sep=pm)}$" for s in sets for m in ("tts", "mean_queue", "max_queue")]
    return f"{label}\n & " + " & ".join(cells) + f"\n & ${r['sumo_episodes']['mean']:.0f}$ & ${r['compute_h']['mean']:.1f}$ \\\\\n"


# ---------------------------------------------------------------- smoke
def stage_smoke(args) -> None:
    """The full path in runs/gru_direct_smoke/<time>: tiny budgets, one profile per set, one SUMO seed."""
    import yaml

    scratch = ROOT / "runs/gru_direct_smoke" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    scratch.mkdir(parents=True)
    for directory in ("src", "scripts", "configs"):
        shutil.copytree(ROOT / directory, scratch / directory, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    def modify(file, update):
        p = scratch / "configs" / file
        obj = yaml.safe_load(p.read_text()); update(obj)
        p.write_text(yaml.safe_dump(obj, sort_keys=False))

    modify("gru_direct.yaml", lambda o: (o["training"].update(n_epochs=1, eval_every=1), o["finetune"].update(epochs=1)))
    modify("ppo.yaml", lambda o: (o["ppo"].update(n_steps=120, batch_size=120, n_epochs=1), o["training"].update(eval_freq=120)))
    modify("env_surrogate.yaml", lambda o: (o["env"].update(n_envs=2), o["training"].update(eval_freq=120)))
    for name in ("val", "test", "ood"):
        p = scratch / f"configs/profiles/{name}.json"
        obj = json.loads(p.read_text()); obj["profiles"] = obj["profiles"][:1]; obj["n"] = 1
        obj["profiles"][0]["sumo_seeds"] = [100]
        p.write_text(json.dumps(obj, indent=2))
    store = resolve(args.store)
    if not (store / "split_index.json").is_file():  # no finished store at hand: 18 constant-control SUMO rollouts
        modify("dataset.yaml", lambda o: o["dataset"].update(n_rollouts=18, mixture={"constant": 1.0}, storage_mandatory_frac=0.0))
        subprocess.run([sys.executable, "scripts/generate_round0_dataset.py", "--workers", str(args.workers),
                        "--study", "smoke_data"], cwd=scratch, env={**runtime_env(), "PYTHONPATH": str(scratch / "src"),
                                                                     "PROFILE_SETS_DIR": str(scratch / "configs/profiles")}, check=True)
        store = scratch / "data/round0"
    cmd = [sys.executable, "-u", "scripts/run_gru_direct_baseline.py", "--stage", "all", "--store", str(store),
           "--seeds", "0", "--members", "2", "--rounds", "1", "--steps", "240", "--top-k", "1", "--workers", str(args.workers),
           "--max-train-files", "8"]
    print("$ " + shlex.join(cmd), flush=True)
    subprocess.run(cmd, cwd=scratch, env={**runtime_env(), "PYTHONPATH": str(scratch / "src"),
                                          "PROFILE_SETS_DIR": str(scratch / "configs/profiles")}, check=True)
    print(f"\nGRU-direct smoke passed: {scratch}\nTiny budgets: an integration check, not a result.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["train", "ppo", "evaluate", "report", "all", "smoke"], required=True)
    ap.add_argument("--store", default="data/round0", help="the finished M14 round-0 store (reused, read only)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--workers", type=int, default=8, help="parallel SUMO workers / concurrent member trainings")
    ap.add_argument("--torch-threads", type=int, default=None, help="CPU threads per PPO process (M14_TORCH_THREADS)")
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=300_000, help="surrogate PPO steps per round")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--parallel-seeds", action="store_true", help="run the seeds' aggregation loops concurrently")
    ap.add_argument("--recover-interrupted", action="store_true",
                    help="redo an aggregation round / evaluation request cut off by a lost session (moved aside, not deleted)")
    ap.add_argument("--sets", nargs="+", default=["test", "ood"])
    ap.add_argument("--reference", default=None, help="root of the finished M14 study for side-by-side rows (report)")
    ap.add_argument("--max-train-files", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--finetune-epochs", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--ppo-set", action="append", default=[], help=argparse.SUPPRESS)
    args = ap.parse_args()
    os.chdir(ROOT)
    if args.torch_threads:
        os.environ["M14_TORCH_THREADS"] = str(args.torch_threads)
    if args.stage == "smoke":
        stage_smoke(args)
        return
    stages = {"train": [stage_train], "ppo": [stage_ppo], "evaluate": [stage_evaluate], "report": [stage_report],
              "all": [stage_train, stage_ppo, stage_evaluate, stage_report]}[args.stage]
    for stage in stages:
        t0 = time.monotonic()
        stage(args)
        print(f"[{PREFIX}] {stage.__name__} done in {(time.monotonic() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
