"""Portable sharded wrapper around the frozen full-test episode worker.

python -u m14/scripts/mpc_diag/run_sharded_test_comparison.py prepare \
    --source-manifest colab/mpc_source_test_manifest.json --workers 12 --out RUN
python -u m14/scripts/mpc_diag/run_sharded_test_comparison.py run --out RUN

The cloud run has a distinct fingerprint and never reuses local episode results.
Four disjoint shards per ensemble give twelve workers with 63 episodes each.
Original controller, simulation, result serialization, and summarizer are reused.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import platform
import signal
import shutil
import subprocess
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = "projected_adam_remaining_zero_test_sharded_v1"


def partition_jobs(jobs, workers):
    """Stable stratified shards; retain original order inside each shard."""
    if type(workers) is not int or workers < 3 or workers % 3:
        raise ValueError("workers must be a positive multiple of three")
    ids = [j["id"] for j in jobs]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate job IDs")
    per_seed = workers // 3
    shards = []
    for seed in (0, 1, 2):
        seed_jobs = [j for j in jobs if j["ensemble_seed"] == seed]
        if len(seed_jobs) < per_seed:
            raise ValueError("Each shard must contain at least one job")
        assignments = {}
        cursor = 0
        for variant in ("free", "blocks6"):
            for split in ("test", "ood"):
                for job in seed_jobs:
                    if job["variant"] == variant and job["split"] == split:
                        assignments[job["id"]] = cursor % per_seed
                        cursor += 1
        for offset in range(per_seed):
            shards.append(dict(index=len(shards), ensemble_seed=seed,
                               job_ids=[j["id"] for j in seed_jobs if assignments.get(j["id"]) == offset]))
    assigned = [name for shard in shards for name in shard["job_ids"]]
    if len(assigned) != len(ids) or set(assigned) != set(ids):
        raise ValueError("Shards must cover all jobs exactly once")
    return shards


def portable_configuration(cfg):
    """Match run_comparison.resources' three relocatable fields exactly.

    network_dir remains recorded in the config and is replaced per episode by
    the original worker. It is never used as an output path in a cloud run.
    """
    cfg = deepcopy(cfg)
    recorded = str(cfg["ensemble_dir"])
    if "/m14/" not in recorded:
        raise ValueError("Checkpoint path must identify the recorded m14 subtree")
    cfg.update(ensemble_dir=str(ROOT / "m14" / recorded.split("/m14/", 1)[1]),
               project_root=str(ROOT / "m14"),
               eval_profiles=str(ROOT / "m14/configs/profiles/val.json"))
    return cfg


def validate_source_manifest(manifest, base):
    if manifest.get("fingerprint") != base.fingerprint(manifest):
        raise ValueError("Source manifest fingerprint mismatch")
    if manifest.get("protocol") != "projected_adam_remaining_zero_test_v1":
        raise ValueError("Expected the original frozen full-test protocol")
    if manifest["settings"] != base.settings():
        raise ValueError("Source controller settings differ from frozen runner")
    if len(manifest["jobs"]) != 756 or manifest["jobs"] != base.make_jobs(manifest["profiles"]):
        raise ValueError("Expected exactly the original 756 ordered jobs")
    for relative, expected in manifest["hashes"].items():
        path = (ROOT / relative).resolve()
        if ROOT not in path.parents or base.sha(path) != expected:
            raise ValueError(f"Changed/missing frozen dependency: {relative}")
    for seed in (0, 1, 2):
        marker = ROOT / f"m14/runs/study/mpc_three_seed_20260925/eval/mpc_s{seed}_test.request.json"
        recorded = json.loads(marker.read_text())["request"]["environment"]
        if portable_configuration(recorded) != portable_configuration(manifest["configurations"][str(seed)]):
            raise ValueError(f"Changed recorded ensemble configuration: seed {seed}")


def runtime_identity(base):
    import numpy
    import scipy
    import torch
    cpu_model = platform.processor()
    mem_total = None
    if Path("/proc/cpuinfo").exists():
        lines = Path("/proc/cpuinfo").read_text().splitlines()
        cpu_model = next((line.split(":", 1)[1].strip() for line in lines
                          if line.startswith("model name")), cpu_model)
    if Path("/proc/meminfo").exists():
        mem_total = next((line.split(":", 1)[1].strip() for line in
                          Path("/proc/meminfo").read_text().splitlines()
                          if line.startswith("MemTotal:")), None)
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    return dict(python=sys.version, torch=torch.__version__, numpy=numpy.__version__,
                scipy=scipy.__version__, platform=platform.platform(),
                sumo=subprocess.check_output(["sumo", "--version"], text=True).splitlines()[0],
                cpu_model=cpu_model, logical_cpus=os.cpu_count(), affinity=affinity,
                memory_total=mem_total, torch_threads=torch.get_num_threads(),
                execution_device="cpu", accelerator_used=False)


def _base():
    # Keep partition and manifest tests lightweight; importing the original
    # runner initializes Torch, which real prepare/run/worker commands need.
    import run_test_comparison
    return run_test_comparison


def prepare(out, source, workers):
    base = _base()
    source_manifest = json.loads(source.read_text())
    validate_source_manifest(source_manifest, base)
    shards = partition_jobs(source_manifest["jobs"], workers)
    identity = runtime_identity(base)
    if (out / "manifest.json").exists():
        manifest = load_cloud_manifest(out, base)
        if (manifest["source_run_fingerprint"] != source_manifest["fingerprint"] or
                manifest["settings"]["workers"] != workers):
            raise ValueError("Existing cloud run has different source or workers")
        print(json.dumps(dict(status="already_prepared", jobs=len(manifest["jobs"]),
                              run_fingerprint=manifest["fingerprint"])), flush=True)
        return
    preparation = dict(source_run_fingerprint=source_manifest["fingerprint"],
                       workers=workers, software=identity, wrapper_sha256=base.sha(__file__))
    marker = out / "preparation.json"
    if out.exists() and any(out.iterdir()):
        if not marker.exists() or json.loads(marker.read_text()) != preparation:
            raise ValueError("New run output must be empty or an identical interrupted preparation")
        if any((out / "episodes").glob("*/result.json")):
            raise ValueError("Unprepared output contains results; refusing to adopt them")
    out.mkdir(parents=True, exist_ok=True)
    base.write_json(marker, preparation)
    # Runs the unchanged six development smoke solves and objective checks on
    # this cloud host. It does not run any of the 756 final evaluation episodes.
    base.prepare(out / "preflight")
    preflight = base.load_manifest(out / "preflight")
    checks = validate_preflight(preflight, source_manifest, base)
    manifest = deepcopy(source_manifest)
    manifest.update(protocol=PROTOCOL, created=base.now(), source_run_fingerprint=source_manifest["fingerprint"],
                    source_software=source_manifest["software"], software=identity,
                    source_verification=source_manifest["verification"], verification=checks,
                    preflight_manifest_fingerprint=preflight["fingerprint"],
                    execution=dict(shards=shards, wrapper_sha256=base.sha(__file__),
                                   original_worker_reused=True, results_from_other_runs_permitted=False),
                    verification_origin="Original prepare checks rerun on this cloud host using development profile 17; all three ensembles and both variants.")
    manifest["settings"]["workers"] = workers
    manifest["configurations"] = {seed: portable_configuration(cfg)
                                  for seed, cfg in source_manifest["configurations"].items()}
    for path in [Path(__file__)] + [ROOT / f"m14/runs/study/mpc_three_seed_20260925/eval/mpc_s{s}_test.request.json"
                                    for s in (0, 1, 2)]:
        manifest["hashes"][str(path.relative_to(ROOT))] = base.sha(path)
    manifest["fingerprint"] = base.fingerprint(manifest)
    (out / "episodes").mkdir(exist_ok=True)
    base.write_json(out / "source_manifest.json", source_manifest)
    for relative in manifest["hashes"]:
        path = ROOT / relative
        if path.suffix in (".py", ".json", ".yaml"):
            target = out / "source_snapshot" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    for shard in shards:
        directory = shard_directory(out, shard)
        directory.mkdir(parents=True, exist_ok=True)
        link = directory / "episodes"
        if not link.is_symlink() and not link.exists():
            link.symlink_to(Path("../../episodes"), target_is_directory=True)
        if link.resolve() != (out / "episodes").resolve():
            raise ValueError("Unexpected existing shard episode directory")
        base.write_json(directory / "shard.json", dict(**shard, run_fingerprint=manifest["fingerprint"]))
    base.write_json(out / "verification.json", dict(status="passed", updated=base.now(), checks=checks,
                    run_fingerprint=manifest["fingerprint"], preflight_manifest_fingerprint=preflight["fingerprint"]))
    # Commit preparation only after every required shard and preflight exists.
    base.write_json(out / "manifest.json", manifest)
    base.write_json(out / "status.json", dict(status="prepared", updated=base.now(), completed=0,
                    total=len(manifest["jobs"]), run_fingerprint=manifest["fingerprint"]))
    print(json.dumps(dict(status="prepared", jobs=len(manifest["jobs"]), workers=workers,
                          jobs_per_worker=[len(s["job_ids"]) for s in shards],
                          run_fingerprint=manifest["fingerprint"])), flush=True)


def validate_preflight(preflight, source, base):
    if (preflight.get("fingerprint") != base.fingerprint(preflight) or
            preflight.get("protocol") != source["protocol"]):
        raise ValueError("Preflight fingerprint/protocol mismatch")
    if preflight["settings"] != base.settings() or preflight["jobs"] != source["jobs"]:
        raise ValueError("Preflight settings/jobs differ from source")
    expected = {s: portable_configuration(c) for s, c in source["configurations"].items()}
    if preflight["configurations"] != expected:
        raise ValueError("Preflight ensemble configurations differ from source")
    if preflight["hashes"] != source["hashes"]:
        raise ValueError("Preflight controller/checkpoint sources differ from source")
    checks = preflight["verification"]
    pairs = [(c["ensemble_seed"], c["variant"]) for c in checks]
    if len(pairs) != 6 or set(pairs) != {(s, v) for s in (0, 1, 2) for v in ("free", "blocks6")}:
        raise ValueError("Preflight must check all ensembles and variants")
    if not all(c["finite_feasible"] is True and c["full_horizon_zero_terminal"] is True for c in checks):
        raise ValueError("Preflight controller checks failed")
    return checks


def load_cloud_manifest(out, base, check_runtime=True):
    manifest = base.load_manifest(out)
    if manifest.get("protocol") != PROTOCOL:
        raise ValueError("Expected a separate cloud-run manifest")
    source = json.loads((out / "source_manifest.json").read_text())
    validate_source_manifest(source, base)
    if manifest["source_run_fingerprint"] != source["fingerprint"]:
        raise ValueError("Cloud/source fingerprint mismatch")
    if manifest["jobs"] != source["jobs"] or manifest["profiles"] != source["profiles"]:
        raise ValueError("Cloud job list/profiles differ from source")
    expected_settings = dict(base.settings(), workers=manifest["settings"]["workers"])
    if manifest["settings"] != expected_settings:
        raise ValueError("Cloud controller settings differ from source")
    if manifest["execution"]["shards"] != partition_jobs(manifest["jobs"], expected_settings["workers"]):
        raise ValueError("Cloud shard assignment mismatch")
    if manifest["configurations"] != {s: portable_configuration(c) for s, c in source["configurations"].items()}:
        raise ValueError("Cloud ensemble configurations differ from source")
    preflight = base.load_manifest(out / "preflight")
    checks = validate_preflight(preflight, source, base)
    if (manifest["preflight_manifest_fingerprint"] != preflight["fingerprint"] or
            manifest["verification"] != checks):
        raise ValueError("Cloud preflight evidence mismatch")
    for key in ("python", "torch", "numpy", "scipy", "platform", "sumo"):
        if preflight["software"][key] != manifest["software"][key]:
            raise ValueError(f"Cloud preflight runtime mismatch: {key}")
    if check_runtime and manifest["software"] != runtime_identity(base):
        raise ValueError("Software/hardware changed; prepare a separate output rather than mixing runtimes")
    return manifest


def shard_directory(out, shard):
    return out / "shards" / f"worker_{shard['index']:02d}"


def worker(out, index):
    base = _base()
    manifest = load_cloud_manifest(out, base)
    shards = manifest["execution"]["shards"]
    if not 0 <= index < len(shards):
        raise ValueError("Invalid shard index")
    shard = shards[index]
    directory = shard_directory(out, shard)
    if (directory / "episodes").resolve() != (out / "episodes").resolve():
        raise ValueError("Shard episode path must resolve to this run's episode directory")
    expected = dict(**shard, run_fingerprint=manifest["fingerprint"])
    if json.loads((directory / "shard.json").read_text()) != expected:
        raise ValueError("Shard evidence/fingerprint mismatch")
    ids = set(shard["job_ids"])
    subset = dict(manifest, jobs=[j for j in manifest["jobs"] if j["id"] in ids])
    # Scope this adapter to the worker process. The unchanged worker serializes
    # the full cloud fingerprint, while its loop sees only its assigned jobs.
    def assigned_manifest(path, validate_sources=True):
        if path.resolve() != directory.resolve():
            raise ValueError("Unexpected worker output path")
        return subset
    base.load_manifest = assigned_manifest
    base.worker(directory, shard["ensemble_seed"])


def run(out):
    base = _base()
    from summarize_test_comparison import summarize_run
    handle = base.lock_file(out / "supervisor.lock")
    processes, probes = {}, []
    started = time.perf_counter()
    prior_handlers = {}
    manifest = load_cloud_manifest(out, base)
    shards = manifest["execution"]["shards"]
    try:
        for shard in shards:
            probes.append(base.lock_file(shard_directory(out, shard) / f"worker_s{shard['ensemble_seed']}.lock"))
    except BlockingIOError as exc:
        raise RuntimeError("Existing shard worker is still running; no new workers launched") from exc
    finally:
        for probe in probes:
            probe.close()
    # Validate existing result identities/artifacts before any child starts.
    summarize_run(out, write=False)
    for job in manifest["jobs"]:
        base.result_for(out, job, manifest)
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Supervisor received signal {signum}")
    for signum in (signal.SIGINT, signal.SIGTERM):
        prior_handlers[signum] = signal.signal(signum, interrupted)
    try:
        for shard in shards:
            directory = shard_directory(out, shard)
            # Remove stale display status only; all completed artifacts remain.
            (directory / f"worker_s{shard['ensemble_seed']}.json").unlink(missing_ok=True)
            with (directory / "worker.log").open("a") as log:
                processes[shard["index"]] = subprocess.Popen(
                    [sys.executable, "-u", str(Path(__file__).resolve()), "worker", "--out", str(out),
                     "--shard", str(shard["index"])], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True)
        while True:
            states = {}
            for shard in shards:
                process = processes[shard["index"]]
                path = shard_directory(out, shard) / f"worker_s{shard['ensemble_seed']}.json"
                state = json.loads(path.read_text()) if path.exists() else dict(status="starting", completed=0)
                state.update(shard=shard["index"], ensemble_seed=shard["ensemble_seed"],
                             worker_pid=process.pid, exit_code=process.poll(), total=len(shard["job_ids"]))
                states[str(shard["index"])] = state
            complete = sum(s["completed"] for s in states.values())
            ended = all(p.poll() is not None for p in processes.values())
            failures = [i for i, p in processes.items() if p.poll() not in (None, 0)]
            status = "complete" if ended and complete == len(manifest["jobs"]) and not failures else "failed" if ended else "running_with_errors" if failures else "running"
            state = dict(status=status, updated=base.now(), pid=os.getpid(), completed=complete,
                         total=len(manifest["jobs"]), workers=states, elapsed_s=time.perf_counter()-started,
                         run_fingerprint=manifest["fingerprint"])
            base.write_json(out / "status.json", state)
            print(json.dumps(dict(status=status, completed=complete, total=len(manifest["jobs"]),
                                  active_workers=sum(p.poll() is None for p in processes.values()),
                                  failed_shards=failures, elapsed_min=round(state["elapsed_s"]/60, 1))), flush=True)
            if ended:
                summarize_run(out)
                if status != "complete":
                    raise RuntimeError("Some shards failed or did not finish; inspect shards/worker_*/worker.log, then resume")
                break
            time.sleep(30)
    except BaseException:
        error = traceback.format_exc()
        for process in processes.values():
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for process in processes.values():
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
        base.write_json(out / "supervisor_error.json", dict(updated=base.now(), error=error,
                        elapsed_s=time.perf_counter()-started, run_fingerprint=manifest["fingerprint"]))
        summary = summarize_run(out)
        base.write_json(out / "status.json", dict(status="interrupted_or_failed", updated=base.now(),
                        completed=summary["completed_episodes"], total=len(manifest["jobs"]), error=error,
                        elapsed_s=time.perf_counter()-started, run_fingerprint=manifest["fingerprint"]))
        raise
    finally:
        for signum, handler in prior_handlers.items():
            signal.signal(signum, handler)
        handle.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "run", "worker"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--shard", type=int)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.mode == "prepare":
        if args.source_manifest is None:
            parser.error("prepare requires --source-manifest")
        prepare(out, args.source_manifest.resolve(), args.workers)
    elif args.mode == "run":
        run(out)
    else:
        if args.shard is None:
            parser.error("worker requires --shard")
        worker(out, args.shard)


if __name__ == "__main__":
    main()
