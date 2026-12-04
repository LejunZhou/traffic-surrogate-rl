"""Verify and run a serial, resumable development pilot (no final test selection).

python m14/scripts/mpc_diag/run_comparison.py verify --out RUN_DIRECTORY
python m14/scripts/mpc_diag/run_comparison.py pilot --out RUN_DIRECTORY
"""
from __future__ import annotations

import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
os.environ.pop("SCENARIO_OVERLAY", None)

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import inspect
import json
from pathlib import Path
import platform
import subprocess
import sys
import textwrap
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
M14 = ROOT / "m14"
sys.path.insert(0, str(M14 / "src"))
os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")

import numpy as np
import scipy
import torch
torch.set_num_threads(1)

from comparison_mpc import ComparisonMPC
from rl.reward import RewardWeights
from rl.sumo_env_wrapper import SumoEnv
import rl.surrogate_mpc as original_module
from rl.surrogate_mpc import SurrogateMPC
from surrogate.deeponet import DeepONetEnsemble
from sumo_env.demand_profiles import DemandProfile
from sumo_env.rollout import rollout_episode, save_rollout_npz


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resources(seed):
    marker = M14 / f"runs/study/mpc_three_seed_20260925/eval/mpc_s{seed}_test.request.json"
    cfg = json.loads(marker.read_text())["request"]["environment"]
    # Resolve the recorded checkpoint path against this checkout if moved.
    recorded = str(cfg["ensemble_dir"])
    ens_dir = M14 / recorded.split("/m14/", 1)[1]
    cfg.update(ensemble_dir=str(ens_dir), project_root=str(M14),
               eval_profiles=str(M14 / "configs/profiles/val.json"))
    return cfg, DeepONetEnsemble.load(ens_dir)


def variants(args=None):
    if args is not None and args.suite in ("remaining_zero", "remaining_terminal"):
        terminal = 0.0 if args.suite == "remaining_zero" else 0.5
        tag = "T0" if terminal == 0.0 else "T0p5"
        return [dict(name=f"{solver}_remaining_{tag}_{'free' if seg == 0 else 'blocks6'}",
                     solver=solver, horizon=120, n_seg=seg, terminal_weight=terminal)
                for solver in ("projected_adam", "lbfgsb", "cem") for seg in (0, 6)]
    return [dict(name="original_adam30_H20", solver="original", horizon=20, n_seg=0)] + [
        dict(name=f"{solver}_H60_{'free' if seg == 0 else 'blocks6'}",
             solver=solver, horizon=60, n_seg=seg)
        for solver in ("projected_adam", "lbfgsb", "cem") for seg in (0, 6)]


def controller(ens, cfg, variant, args):
    options = {k: v for k, v in variant.items() if k != "name"}
    terminal_weight = options.pop("terminal_weight", 0.5)
    return ComparisonMPC(ens, RewardWeights.from_config(cfg["reward"]),
                         discharge_vph=cfg["ramp_discharge_vph"], terminal_weight=terminal_weight,
                         iters=30, lr=0.1, budget_s=args.budget_s,
                         solver_seed=args.solver_seed, max_iterations=300,
                         pop=64, elites=8, **options)


def provenance(args, cfg):
    paths = [Path(__file__), Path(__file__).with_name("comparison_mpc.py"),
             Path(__file__).with_name("diag_mpc.py"),
             M14/"src/rl/surrogate_mpc.py", M14/"src/rl/sumo_env_wrapper.py",
             M14/"src/surrogate/deeponet.py", M14/"src/sumo_env/rollout.py",
             M14/"configs/scenario.yaml", M14/"configs/demand.yaml",
             M14/"configs/profiles/val.json"]
    ensemble = Path(cfg["ensemble_dir"])
    paths += [ensemble/"manifest.json"] + sorted(ensemble.glob("member_*/best.pt"))
    return dict(hashes={str(p.relative_to(ROOT)): sha(p) for p in paths},
                python=sys.version, torch=torch.__version__, numpy=np.__version__,
                scipy=scipy.__version__, platform=platform.platform(),
                sumo=subprocess.check_output(["sumo", "--version"], text=True).splitlines()[0])


def verify(args, cfg, ens):
    profiles = json.loads((M14/"configs/profiles/val.json").read_text())["profiles"]
    profile = DemandProfile.from_dict(next(p for p in profiles if p["index"] == 17))
    env = SimpleNamespace(mainline_profile=profile.mainline_vph, ramp_profile=profile.ramp_vph)
    # Capture the actual original solver's objective before its first update.
    source = textwrap.dedent(inspect.getsource(SurrogateMPC._solve))
    source = source.replace("opt.step()", "self.parity_cost = float(cost.detach()); opt.step()")
    namespace = dict(original_module.__dict__)
    exec(source, namespace)
    class CapturedOriginal(SurrogateMPC):
        _solve = namespace["_solve"]

    checks = []
    remaining = args.suite in ("remaining_zero", "remaining_terminal")
    cases = [(ens.K, k) for k in (0, 20, ens.K-2)] if remaining else [(20, 0), (60, 0), (20, 20), (60, 20)]
    terminal_weight = 0.0 if args.suite == "remaining_zero" else 0.5
    for H, k in cases:
        c = controller(ens, cfg, dict(solver="lbfgsb", horizon=H, n_seg=6,
                                     terminal_weight=terminal_weight), args)
        o = CapturedOriginal(ens, c.w, horizon=H, iters=1, lr=0., discharge_vph=c.D,
                             terminal_weight=terminal_weight)
        for obj in (c, o):
            obj.reset(env)
            if k:
                obj.q_r_hist[:k] = 300.
                obj.Q = 20.
                obj.cum_offered = float(np.sum(obj.d[:k]+obj.r[:k])*obj.dt/3600.)
                obj.cum_served = obj.cum_offered * 0.7
                obj.rho_offset[:] = 2.
        o._solve(k)
        P = c._prepare(k)
        effective_H = P["H"]
        assert effective_H == min(H, ens.K-k)
        u = torch.full((1, effective_H), 0.5)
        value, _, fields = c._plant_cost(u, P, return_fields=True)
        running_cost = ((fields["on_road"]+fields["Qs"]+fields["backlog"]) * c.dt/3600.).sum(1)/c.w.tts_scale
        endpoint_waiting_cost = (fields["Qs"][:, -1]+fields["backlog"][:, -1])*c.dt/3600./c.w.tts_scale
        expected_terminal = terminal_weight*endpoint_waiting_cost
        assert c.terminal_weight == terminal_weight
        torch.testing.assert_close(value, running_cost+expected_terminal, rtol=1e-6, atol=1e-6)
        if args.suite == "remaining_terminal":
            c.terminal_weight = 0.0
            zero_value = c._plant_cost(u, P)[0]
            c.terminal_weight = terminal_weight
            torch.testing.assert_close(value-zero_value, expected_terminal, rtol=1e-4, atol=1e-5)
            assert float(expected_terminal[0]) > 0, "Terminal check must exercise a nonzero penalty"
        error = abs(float(value.detach()[0]) - o.parity_cost)
        assert error <= 1e-4 + 1e-5*abs(o.parity_cost), (H, k, error)
        idx = c._seg_index(effective_H)
        x = torch.linspace(0.31, 0.61, min(6, effective_H)).unsqueeze(0).requires_grad_(True)
        value, _ = c._cost(x[:, idx], P)
        grad, = torch.autograd.grad(value.sum(), x)
        generator = torch.Generator().manual_seed(811+k+H)
        direction = torch.randn(x.shape, generator=generator)
        direction /= direction.norm()
        eps = 0.002
        with torch.no_grad():
            plus = c._cost((x+eps*direction)[:, idx], P)[0]
            minus = c._cost((x-eps*direction)[:, idx], P)[0]
        finite = float((plus-minus)[0]/(2*eps))
        automatic = float((grad*direction).sum())
        relative = abs(finite-automatic)/max(1., abs(finite), abs(automatic))
        assert relative < 0.05, (H, k, finite, automatic)
        checks.append(dict(H=H, effective_H=effective_H, k=k, terminal_weight=terminal_weight,
                           zero_terminal_equals_running_cost=terminal_weight == 0.0,
                           expected_terminal_cost=float(expected_terminal[0].detach()),
                           objective_abs_error=error,
                           derivative_fd=finite, derivative_autograd=automatic,
                           derivative_relative_error=relative))

    solves = []
    for variant in [v for v in variants(args) if v["solver"] != "original"]:
        c = controller(ens, cfg, variant, args)
        c.reset(env)
        action = c._solve(0)
        trace = c.trace[-1]
        assert np.isfinite(action) and 0 <= action <= 1
        assert trace["feasible"] and trace["best_cost"] <= trace["initial_cost"]+1e-6
        solves.append({"variant": variant["name"], **{k: trace[k] for k in
                       ("solve_s", "initial_cost", "best_cost", "termination", "objective_calls")}})
    report = dict(status="passed", time=now(), suite=args.suite, checks=checks, smoke_solves=solves,
                  provenance=provenance(args, cfg))
    write_json(args.out/"verification.json", report)
    print(json.dumps(report), flush=True)


class LiveController:
    def __init__(self, inner, callback):
        self.inner, self.callback = inner, callback

    def reset(self, env):
        self.inner.reset(env)

    def __call__(self, obs, info):
        result = self.inner(obs, info)
        if len(self.inner.trace) % 10 == 0 or len(self.inner.trace) == 1:
            self.callback()
        return result


def pilot(args, cfg, ens):
    evidence = json.loads((args.out/"verification.json").read_text())
    prov = provenance(args, cfg)
    assert evidence["status"] == "passed" and evidence["provenance"] == prov, "Reverify changed code/environment"
    assert evidence["suite"] == args.suite
    if args.suite in ("remaining_zero", "remaining_terminal"):
        assert ens.K == 120, "Remaining-horizon suite assumes the 120-step study"
    all_profiles = json.loads((M14/"configs/profiles/val.json").read_text())["profiles"]
    profiles = [next(p for p in all_profiles if p["index"] == i) for i in args.profiles]
    for p in profiles:
        assert p["set"] == "val"
    manifest = dict(protocol="development_pilot_v2", suite=args.suite, ensemble_seed=args.ensemble_seed,
                    profiles=profiles, variants=variants(args), budget_s=args.budget_s,
                    solver_seed=args.solver_seed, cpu_threads=1, workers=1,
                    selection="Exploratory pilot only; confirm settings on all 18 development profiles",
                    provenance=prov, environment=cfg,
                    budget_policy="Soft wall budget including preparation; atomic calls and final prediction may overrun",
                    profile_rule="Indices 2 and 8 represent lower/middle demand; index 17 is maximum peak demand. Chosen without pilot outcomes.")
    manifest_path = args.out/"manifest.json"
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text()) == manifest, "Cannot resume with a different manifest"
    else:
        write_json(manifest_path, manifest)
    # Exclude one-time optimizer initialization from per-decision measurements.
    dummy = torch.tensor([0.5], requires_grad=True)
    torch.optim.Adam([dummy], lr=0.1)
    rows = []
    started = time.perf_counter()
    total = len(profiles)*len(variants(args))
    for variant in variants(args):
        for pd in profiles:
            name = f"{variant['name']}_val{pd['index']:03d}_s{pd['sumo_seeds'][0]}"
            directory = args.out/name
            directory.mkdir(exist_ok=True)
            result_path = directory/"result.json"
            if result_path.exists():
                rows.append(json.loads(result_path.read_text()))
                continue
            environment = dict(cfg, network_dir=str(directory/"network"))
            env = SumoEnv(environment)
            c = controller(ens, cfg, variant, args)

            def progress():
                write_json(directory/"trace.partial.json", c.trace)
                write_json(args.out/"status.json", dict(status="running", updated=now(),
                           pid=os.getpid(), completed=len(rows), total=total, current=name,
                           step=len(c.trace), steps_per_episode=ens.K,
                           elapsed_s=time.perf_counter()-started))

            progress()
            print(f"START {name}", flush=True)
            try:
                result = rollout_episode(env, LiveController(c, progress), reset_options={
                    "profile": DemandProfile.from_dict(pd), "sumo_seed": pd["sumo_seeds"][0]})
                save_rollout_npz(directory/"rollout.npz", result,
                                 {"profile": pd, "sumo_seed": pd["sumo_seeds"][0],
                                  "policy": name, "controller": c.spec, "purpose": "development"}, env=env)
            finally:
                env.close()
            write_json(directory/"trace.json", c.trace)
            times = np.array([t["solve_s"] for t in c.trace])
            row = dict(name=name, variant=variant["name"], profile_index=pd["index"],
                       sumo_seed=pd["sumo_seeds"][0], ensemble_seed=args.ensemble_seed,
                       metrics=result["metrics"], mean_solve_s=float(times.mean()),
                       p95_solve_s=float(np.quantile(times, 0.95)), max_solve_s=float(times.max()),
                       deadline_misses=int((times > ens.dt).sum()),
                       budget_overruns=int((times > args.budget_s).sum()),
                       action_total_variation=float(np.abs(np.diff(result["arrays"]["action_requested"])).sum()),
                       solver_terminations=dict(Counter(str(t["termination"]) for t in c.trace)))
            write_json(result_path, row)
            rows.append(row)
            write_json(args.out/"results.json", rows)
            print(json.dumps(row), flush=True)
    summary = []
    for variant in variants(args):
        group = [r for r in rows if r["variant"] == variant["name"]]
        summary.append(dict(variant=variant["name"], episodes=len(group),
                            mean_tts_veh_h=float(np.mean([r["metrics"]["tts_veh_h"] for r in group])),
                            mean_solve_s=float(np.mean([r["mean_solve_s"] for r in group]))))
    write_json(args.out/"summary.json", summary)
    write_json(args.out/"status.json", dict(status="complete", updated=now(), pid=os.getpid(),
                                           completed=len(rows), total=total,
                                           elapsed_s=time.perf_counter()-started))
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["verify", "pilot"])
    parser.add_argument("--suite", choices=["pilot", "remaining_zero", "remaining_terminal"], default="pilot")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ensemble-seed", type=int, default=0)
    parser.add_argument("--profiles", type=int, nargs="+", default=[17, 8, 2])
    parser.add_argument("--budget-s", type=float, default=1.0)
    parser.add_argument("--solver-seed", type=int, default=20261008)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        cfg, ens = resources(args.ensemble_seed)
        (verify if args.mode == "verify" else pilot)(args, cfg, ens)
    except Exception:
        write_json(args.out/"status.json", dict(status="failed", updated=now(),
                                               pid=os.getpid(), error=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
