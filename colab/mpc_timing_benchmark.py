"""Portable CPU timing probe of unchanged MPC; development snapshots only."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'm14/scripts/mpc_diag'))
from run_comparison import controller, resources
from sumo_env.demand_profiles import DemandProfile
import numpy as np
import scipy
import torch

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass


def command(args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        return str(exc)


def inventory():
    cpu = platform.processor()
    if Path('/proc/cpuinfo').exists():
        cpu = next((line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                    if line.startswith('model name')), cpu)
    elif platform.system() == 'Darwin':
        cpu = command(['sysctl', '-n', 'machdep.cpu.brand_string'])
    quota = {str(p): p.read_text().strip() for p in (Path('/sys/fs/cgroup/cpu.max'), Path('/sys/fs/cgroup/cpu/cpu.cfs_quota_us'), Path('/sys/fs/cgroup/cpu/cpu.cfs_period_us')) if p.exists()}
    gpu = command(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader']) if shutil.which('nvidia-smi') else 'No nvidia-smi'
    return dict(platform=platform.platform(), cpu=cpu, logical_cpus=os.cpu_count(),
                available_cpus=len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
                cgroup_cpu_quota=quota, gpu_inventory=gpu, solver_device='cpu', torch_cuda_available=torch.cuda.is_available(),
                python=sys.version.split()[0], torch=torch.__version__, scipy=scipy.__version__,
                numpy=np.__version__, torch_threads=torch.get_num_threads(),
                sumo=command(['sumo', '--version']).splitlines()[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=ROOT/'mpc_timing_results.json')
    parser.add_argument('--snapshots', type=Path, default=ROOT/'colab/mpc_timing_snapshots.json')
    parser.add_argument('--max-cases', type=int, default=12, help='Use 1 for a setup smoke check')
    args = parser.parse_args()
    cfg, ens = resources(0)
    raw = json.loads(args.snapshots.read_text())
    assert raw['profile_index'] == 17 and raw['split'] == 'val'
    profiles = json.loads((ROOT/'m14/configs/profiles/val.json').read_text())['profiles']
    pd = next(p for p in profiles if p['index'] == 17)
    assert pd['set'] == 'val'
    profile = DemandProfile.from_dict(pd)
    env = SimpleNamespace(mainline_profile=profile.mainline_vph, ramp_profile=profile.ramp_vph)
    settings = SimpleNamespace(budget_s=1.0, solver_seed=20261008)
    # Warm imports/optimizer initialization outside the reported solve time.
    torch.optim.Adam([torch.tensor([0.5], requires_grad=True)], lr=0.1)
    hardware = inventory()
    print(json.dumps(hardware, indent=2), flush=True)
    rows = []
    cases = [(state, H, seg) for state in raw['states'] for H in (120, 60) for seg in (0, 6)][:args.max_cases]
    for state, H, seg in cases:
        variant = dict(solver='projected_adam', horizon=H, n_seg=seg, terminal_weight=0.0)
        c = controller(ens, cfg, variant, settings)
        c.reset(env)
        c.restore(state)
        # Initialize kernels once for this shape; fixed and wall-time solves start
        # from the identical frozen state and do not call SUMO or advance a trajectory.
        c.budget_s = 600.
        c.max_iterations = 1
        c._solve(state['k'])
        for mode, budget, iterations in [('fixed_10_updates', 600., 10), ('one_second_budget', 1., 300)]:
            c.restore(state)
            c.budget_s, c.max_iterations = budget, iterations
            began = time.perf_counter()
            c._solve(state['k'])
            external_elapsed = time.perf_counter()-began
            trace = c.trace[-1]
            row = dict(mode=mode, k=state['k'], nominal_horizon=H, effective_horizon=min(H, ens.K-state['k']),
                       representation='free' if seg == 0 else 'blocks6', seconds=trace['solve_s'],
                       external_seconds=external_elapsed, iterations=trace['iterations'],
                       objective_calls=trace['objective_calls'], best_cost=trace['best_cost'],
                       initial_cost=trace['initial_cost'], u0=trace['u0'], termination=trace['termination'])
            if mode == 'fixed_10_updates':
                assert row['iterations'] == 10
            rows.append(row)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            report = dict(status='running', updated=datetime.now(timezone.utc).isoformat(), hardware=hardware,
                          snapshot_provenance={k:v for k,v in raw.items() if k != 'states'},
                          cases_completed=len(rows), planned_solves=2*len(cases), results=rows)
            args.out.write_text(json.dumps(report, indent=2)+'\n')
            print(f"{mode:18s} k={state['k']:3d} H={H:3d} {row['representation']:7s}: {row['seconds']:.3f}s / {row['iterations']} updates", flush=True)
    report['status'] = 'complete'
    report['interpretation'] = ('Hardware probe only, not policy evaluation. Fixed-iteration solves measure CPU speed. '
        'The unchanged controller intentionally consumes about one second per action; faster hardware mainly '
        'allows more updates within that second, so speed alone does not shorten an episode proportionally. '
        'GPU inventory is reported but this controller computes on CPU. Software differences can affect timings and actions.')
    args.out.write_text(json.dumps(report, indent=2)+'\n')
    print('Saved:', args.out, flush=True)

if __name__ == '__main__':
    main()
