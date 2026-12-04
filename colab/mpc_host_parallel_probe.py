"""Bounded concurrent CPU probe; invokes the unchanged snapshot benchmark."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time


def host_snapshot():
    ram = {}
    meminfo = Path('/proc/meminfo')
    if meminfo.exists():
        for line in meminfo.read_text().splitlines():
            key, value = line.split(':', 1)
            if key in ('MemTotal', 'MemAvailable', 'SwapTotal', 'SwapFree'):
                ram[key + '_bytes'] = int(value.split()[0]) * 1024
    files = [
        '/sys/fs/cgroup/cpu.max', '/sys/fs/cgroup/cpu.stat',
        '/sys/fs/cgroup/cpuset.cpus.effective',
        '/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory.current',
        '/sys/fs/cgroup/cpu/cpu.cfs_quota_us',
        '/sys/fs/cgroup/cpu/cpu.cfs_period_us',
        '/sys/fs/cgroup/cpu/cpu.stat',
    ]
    counters = {}
    for name in files:
        path = Path(name)
        if path.exists():
            value = path.read_text().strip()
            counters[name] = ({k: int(v) for k, v in
                               (line.split() for line in value.splitlines())}
                              if path.name == 'cpu.stat' else value)
    return dict(utc=datetime.now(timezone.utc).isoformat(),
                platform=platform.platform(), logical_cpus=os.cpu_count(),
                affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
                load_average=list(os.getloadavg()) if hasattr(os, 'getloadavg') else None,
                ram=ram, cgroup=counters)


def stats(values):
    return dict(n=len(values), mean=statistics.mean(values),
                median=statistics.median(values), min=min(values), max=max(values))


def run_child(worker, args, benchmark):
    report_path = args.out_dir / f'worker_{worker}.json'
    log_path = args.out_dir / f'worker_{worker}.log'
    command = [sys.executable, '-u', str(benchmark), '--max-cases',
               str(args.max_cases), '--out', str(report_path)]
    began = time.perf_counter()
    error, returncode = None, None
    with log_path.open('w') as log:
        try:
            result = subprocess.run(command, cwd=benchmark.parent.parent,
                                    stdout=log, stderr=subprocess.STDOUT,
                                    timeout=args.timeout_s, check=False)
            returncode = result.returncode
        except subprocess.TimeoutExpired:
            error = f'Child killed after {args.timeout_s:g} seconds'
        except OSError as exc:
            error = str(exc)
    elapsed = time.perf_counter() - began
    raw = None
    if report_path.exists():
        try:
            raw = json.loads(report_path.read_text())
        except (ValueError, OSError) as exc:
            error = error or f'Unreadable child report: {exc}'
    child = dict(worker=worker, returncode=returncode, elapsed_s=elapsed,
                 error=error, raw_report=str(report_path), log=str(log_path),
                 status=raw.get('status') if raw else 'missing_report',
                 cases_completed=raw.get('cases_completed', 0) if raw else 0,
                 hardware=raw.get('hardware') if raw else None)
    print(json.dumps(child), flush=True)
    return child, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--max-cases', type=int, default=4,
                        help='First four cases cover k=0, H120/H60, free/blocks6')
    parser.add_argument('--out-dir', type=Path, required=True,
                        help='Must be a new directory to avoid stale reports')
    parser.add_argument('--timeout-s', type=float, default=600.)
    args = parser.parse_args()
    if not 1 <= args.workers <= 32 or not 1 <= args.max_cases <= 12 or not 0 < args.timeout_s <= 3600:
        parser.error('Use 1..32 workers, 1..12 cases, and a timeout in (0, 3600] seconds')
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    benchmark = Path(__file__).resolve().with_name('mpc_timing_benchmark.py')
    before, began = host_snapshot(), time.perf_counter()
    children, groups = [], {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_child, worker, args, benchmark) for worker in range(args.workers)]
        for future in as_completed(futures):
            child, raw = future.result()
            children.append(child)
            for row in (raw or {}).get('results', []):
                key = f"H{row['nominal_horizon']}_{row['representation']}"
                group = groups.setdefault(key, {})
                for field in ('seconds', 'iterations'):
                    group.setdefault(f"{row['mode']}_{field}", []).append(row[field])
    elapsed, after = time.perf_counter() - began, host_snapshot()
    deltas = {path: {key: value - before['cgroup'][path][key]
                     for key, value in values.items() if key in before['cgroup'][path]}
              for path, values in after['cgroup'].items()
              if isinstance(values, dict) and isinstance(before['cgroup'].get(path), dict)}
    complete = all(c['returncode'] == 0 and c['status'] == 'complete'
                   and c['cases_completed'] == args.max_cases * 2 for c in children)
    report = dict(status='complete' if complete else 'failed', workers=args.workers,
                  max_cases=args.max_cases, child_timeout_s=args.timeout_s, elapsed_s=elapsed,
                  benchmark_sha256=hashlib.sha256(benchmark.read_bytes()).hexdigest(),
                  before=before, after=after, cpu_counter_deltas=deltas,
                  children=sorted(children, key=lambda c: c['worker']),
                  aggregates={key: {field: stats(values) for field, values in group.items()}
                              for key, group in sorted(groups.items())},
                  interpretation='Concurrent host CPU timing only, not SUMO policy evaluation. '
                  'Each child retains one Torch/BLAS thread and unchanged solver code. '
                  'Partial results remain identifiable by child status; hardware/software are recorded per child.')
    destination = args.out_dir / 'summary.json'
    destination.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(status=report['status'], elapsed_s=elapsed,
                          aggregates=report['aggregates'], summary=str(destination)), indent=2), flush=True)
    return 0 if complete else 1


if __name__ == '__main__':
    raise SystemExit(main())
