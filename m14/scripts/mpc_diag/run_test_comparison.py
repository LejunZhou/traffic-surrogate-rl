"""Frozen three-ensemble ID/OOD evaluation of remaining-horizon Projected Adam.

prepare --out RUN verifies all ensembles and freezes 756 jobs.
run --out RUN supervises three resumable, single-thread workers.
worker --out RUN --ensemble-seed SEED is the internal worker entry point.
"""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

from run_comparison import (ROOT, M14, resources, provenance, controller, now,
                            sha, write_json, LiveController, np, torch,
                            SumoEnv, DemandProfile, rollout_episode, save_rollout_npz)


def fingerprint(data):
    payload = {k: v for k, v in data.items() if k != "fingerprint"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def make_jobs(profiles):
    jobs = []
    for ensemble_seed in (0, 1, 2):
        # Interleave splits and alternate paired variant order without selecting
        # anything from test outcomes.
        for i in range(max(len(profiles[s]) for s in ("test", "ood"))):
            for split in ("test", "ood"):
                if i >= len(profiles[split]):
                    continue
                p = profiles[split][i]
                assert p["set"] == split and p["sumo_seeds"] == [100, 101, 102]
                for sumo_seed in p["sumo_seeds"]:
                    order = ("free", "blocks6") if (i+sumo_seed) % 2 == 0 else ("blocks6", "free")
                    for variant in order:
                        job_id = f"s{ensemble_seed}_{variant}_{split}{p['index']:03d}_sumo{sumo_seed}"
                        jobs.append(dict(id=job_id, ensemble_seed=ensemble_seed, variant=variant,
                                         split=split, profile_index=p["index"], sumo_seed=sumo_seed))
    return jobs


def options(variant):
    return dict(solver="projected_adam", horizon=120, terminal_weight=0.,
                n_seg=0 if variant == "free" else 6)


def settings():
    return dict(budget_s=1., solver_seed=20261008, learning_rate=0.1,
                max_iterations=300, workers=3, threads_per_worker=1,
                action_interval_s=30, horizon="120-k", terminal_weight=0.,
                solvers=["projected_adam"], variants=["free", "blocks6"])


def controller_args():
    return SimpleNamespace(budget_s=1., solver_seed=20261008)


def load_manifest(out, validate_sources=True):
    manifest = json.loads((out/"manifest.json").read_text())
    assert manifest["fingerprint"] == fingerprint(manifest), "Manifest fingerprint mismatch"
    if validate_sources:
        for relative, expected in manifest["hashes"].items():
            assert sha(ROOT/relative) == expected, f"Changed experiment dependency: {relative}"
    return manifest


def result_for(out, job, manifest):
    path = out/"episodes"/job["id"]/"result.json"
    if not path.exists():
        return None
    row = json.loads(path.read_text())
    assert row["run_fingerprint"] == manifest["fingerprint"], f"Wrong run: {path}"
    assert all(type(row[k]) is type(v) and row[k] == v for k, v in job.items()), f"Wrong job identity: {path}"
    for key in ("tts_veh_h", "episode_queue_mean", "episode_queue_max"):
        assert np.isfinite(row["metrics"][key]), f"Invalid metric {key}: {path}"
    for filename in ("rollout.npz", "trace.json"):
        artifact = path.parent/filename
        assert artifact.exists() and artifact.stat().st_size > 0, f"Missing saved artifact: {artifact}"
    return row


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    if (out/"manifest.json").exists():
        manifest = load_manifest(out)
        print(json.dumps(dict(status="already_prepared", jobs=len(manifest["jobs"]))))
        return
    profiles = {s: json.loads((M14/f"configs/profiles/{s}.json").read_text())["profiles"]
                for s in ("test", "ood")}
    assert len(profiles["test"]) == 30 and len(profiles["ood"]) == 12
    jobs = make_jobs(profiles)
    assert len(jobs) == 756 and len({j["id"] for j in jobs}) == 756
    configs, checks, hashes, software = {}, [], {}, None
    validation = json.loads((M14/"configs/profiles/val.json").read_text())["profiles"]
    val = DemandProfile.from_dict(next(p for p in validation if p["index"] == 17))
    env_stub = SimpleNamespace(mainline_profile=val.mainline_vph, ramp_profile=val.ramp_vph)
    # Use development data only for preflight checks on all three ensembles.
    for seed in (0, 1, 2):
        cfg, ens = resources(seed)
        assert ens.K == 120 and ens.dt == 30 and ens.M == 5
        configs[str(seed)] = cfg
        prov = provenance(controller_args(), cfg)
        hashes.update(prov.pop("hashes"))
        if software is None:
            software = prov
        assert software == prov
        for variant in ("free", "blocks6"):
            c = controller(ens, cfg, options(variant), controller_args())
            c.reset(env_stub)
            for k in (0, 20, 119):
                P = c._prepare(k)
                assert P["H"] == 120-k and c.terminal_weight == 0.
                u = torch.full((1, P["H"]), 0.4)
                with torch.no_grad():
                    cost, _, fields = c._plant_cost(u, P, return_fields=True)
                expected = ((fields["on_road"]+fields["Qs"]+fields["backlog"])*c.dt/3600.).sum(1)/c.w.tts_scale
                torch.testing.assert_close(cost, expected, rtol=1e-6, atol=1e-6)
            c._solve(0)
            trace = c.trace[-1]
            assert trace["feasible"] and trace["best_cost"] <= trace["initial_cost"]+1e-6
            checks.append(dict(ensemble_seed=seed, variant=variant,
                               solve_s=trace["solve_s"], iterations=trace["iterations"],
                               finite_feasible=True, full_horizon_zero_terminal=True))
        del ens
    paths = list((M14/"src").rglob("*.py")) + list((M14/"configs").rglob("*.yaml"))
    paths += [M14/f"configs/profiles/{s}.json" for s in ("test", "ood")]
    paths += [Path(__file__), Path(__file__).with_name("summarize_test_comparison.py")]
    for path in paths:
        hashes[str(path.relative_to(ROOT))] = sha(path)
    for relative in hashes:
        source = ROOT/relative
        if source.suffix in (".py", ".yaml", ".json"):
            dest = out/"source_snapshot"/relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
    manifest = dict(protocol="projected_adam_remaining_zero_test_v1", created=now(),
                    settings=settings(), profiles=profiles, jobs=jobs, configurations=configs,
                    hashes=hashes, software=software,
                    verification=checks,
                    interpretation="Repeated benchmark: five old test profiles informed exploratory MPC diagnosis. No test-driven selection during this run.",
                    aggregation="Episode means per ensemble and split, then mean and sample SD across ensembles 0/1/2.",
                    budget_policy="One-second soft wall budget including preparation; atomic evaluations can overrun. CPU load can affect update counts.",
                    cost_accounting="Final evaluation episodes excluded from training/tuning cost; report online latency separately.")
    manifest["fingerprint"] = fingerprint(manifest)
    write_json(out/"manifest.json", manifest)
    write_json(out/"verification.json", dict(status="passed", updated=now(), checks=checks,
                                             run_fingerprint=manifest["fingerprint"]))
    write_json(out/"status.json", dict(status="prepared", updated=now(), completed=0, total=len(jobs)))
    print(json.dumps(dict(status="prepared", jobs=len(jobs), checks=checks)), flush=True)


def lock_file(path):
    handle = path.open("a+")
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    handle.seek(0); handle.truncate(); handle.write(str(os.getpid())); handle.flush()
    return handle


def worker(out, seed):
    handle = lock_file(out/f"worker_s{seed}.lock")
    manifest = load_manifest(out)
    jobs = [j for j in manifest["jobs"] if j["ensemble_seed"] == seed]
    cfg, ens = resources(seed)
    assert cfg == manifest["configurations"][str(seed)]
    dummy = torch.tensor([0.5], requires_grad=True)
    torch.optim.Adam([dummy], lr=0.1)
    completed = 0
    started = time.perf_counter()
    status_path = out/f"worker_s{seed}.json"
    try:
        for job in jobs:
            if result_for(out, job, manifest) is not None:
                completed += 1
                continue
            directory = out/"episodes"/job["id"]
            directory.mkdir(parents=True, exist_ok=True)
            profile = next(p for p in manifest["profiles"][job["split"]] if p["index"] == job["profile_index"])
            environment = dict(cfg, network_dir=str(directory/"network"))
            env = SumoEnv(environment)
            c = controller(ens, cfg, options(job["variant"]), controller_args())
            began = time.perf_counter()

            def progress():
                write_json(directory/"trace.partial.json", c.trace)
                write_json(status_path, dict(status="running", updated=now(), pid=os.getpid(),
                           ensemble_seed=seed, completed=completed, total=len(jobs),
                           current=job, step=len(c.trace), steps_per_episode=ens.K,
                           elapsed_s=time.perf_counter()-started))

            progress()
            print(f"START {job['id']}", flush=True)
            try:
                result = rollout_episode(env, LiveController(c, progress), reset_options={
                    "profile": DemandProfile.from_dict(profile), "sumo_seed": job["sumo_seed"]})
                save_rollout_npz(directory/"rollout.npz", result,
                                 dict(profile=profile, controller=c.spec, policy=job["id"],
                                      sumo_seed=job["sumo_seed"], purpose="final_evaluation",
                                      run_fingerprint=manifest["fingerprint"]), env=env)
            finally:
                env.close()
            assert len(c.trace) == ens.K
            write_json(directory/"trace.json", c.trace)
            times = np.asarray([t["solve_s"] for t in c.trace])
            row = dict(**job, run_fingerprint=manifest["fingerprint"], metrics=result["metrics"],
                       elapsed_s=time.perf_counter()-began, completed_utc=now(),
                       mean_solve_s=float(times.mean()), p95_solve_s=float(np.quantile(times, .95)),
                       max_solve_s=float(times.max()), deadline_misses=int((times > ens.dt).sum()),
                       budget_overruns=int((times > 1.).sum()),
                       mean_iterations=float(np.mean([t["iterations"] for t in c.trace])),
                       action_total_variation=float(np.abs(np.diff(result["arrays"]["action_requested"])).sum()),
                       terminations=dict(Counter(str(t["termination"]) for t in c.trace)))
            for key in ("tts_veh_h", "episode_queue_mean", "episode_queue_max"):
                assert np.isfinite(row["metrics"][key])
            write_json(directory/"result.json", row)
            completed += 1
            progress()
            print(json.dumps(dict(id=job["id"], tts=row["metrics"]["tts_veh_h"],
                                  completed=completed, total=len(jobs), elapsed_s=row["elapsed_s"])), flush=True)
        write_json(status_path, dict(status="complete", updated=now(), pid=os.getpid(),
                   ensemble_seed=seed, completed=completed, total=len(jobs), elapsed_s=time.perf_counter()-started))
    except BaseException:
        write_json(status_path, dict(status="failed", updated=now(), pid=os.getpid(),
                   ensemble_seed=seed, completed=completed, total=len(jobs), error=traceback.format_exc()))
        raise
    finally:
        handle.close()


def run(out):
    from summarize_test_comparison import summarize_run
    handle = lock_file(out/"supervisor.lock")
    manifest = load_manifest(out)
    probes = []
    try:
        for seed in (0, 1, 2):
            probes.append(lock_file(out/f"worker_s{seed}.lock"))
    except BlockingIOError as error:
        raise RuntimeError("A previous worker is still running. Inspect worker status/PID before resuming; no new workers launched.") from error
    finally:
        for probe in probes:
            probe.close()
    processes = {}
    started = time.perf_counter()
    for seed in (0, 1, 2):
        with (out/f"worker_s{seed}.log").open("a") as log:
            p = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()),
                                  "worker", "--out", str(out), "--ensemble-seed", str(seed)],
                                 cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        processes[seed] = p
    while True:
        states = {}
        for seed, p in processes.items():
            path = out/f"worker_s{seed}.json"
            states[str(seed)] = json.loads(path.read_text()) if path.exists() else {"status": "starting", "completed": 0}
            states[str(seed)]["worker_pid"] = p.pid
            states[str(seed)]["exit_code"] = p.poll()
        complete = sum(s["completed"] for s in states.values())
        ended = all(p.poll() is not None for p in processes.values())
        failed = any(p.poll() not in (None, 0) for p in processes.values())
        state = "failed" if ended and failed else "complete" if ended and complete == len(manifest["jobs"]) else "running"
        if ended and state == "running":
            state = "failed"
        write_json(out/"status.json", dict(status=state, updated=now(), pid=os.getpid(),
                   completed=complete, total=len(manifest["jobs"]), workers=states,
                   elapsed_s=time.perf_counter()-started, run_fingerprint=manifest["fingerprint"]))
        if ended:
            summarize_run(out, write=True)
            if state != "complete":
                raise RuntimeError("Evaluation workers did not all complete; inspect worker logs/status")
            break
        time.sleep(15)
    handle.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "run", "worker"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ensemble-seed", type=int, choices=[0, 1, 2])
    args = parser.parse_args()
    out = args.out.resolve()
    if args.mode == "prepare":
        prepare(out)
    elif args.mode == "worker":
        assert args.ensemble_seed is not None
        worker(out, args.ensemble_seed)
    else:
        run(out)


if __name__ == "__main__":
    main()
