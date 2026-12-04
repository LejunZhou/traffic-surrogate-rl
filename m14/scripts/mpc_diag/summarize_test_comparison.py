"""Validate and summarize the frozen three-ensemble MPC test evaluation.

Usage: python m14/scripts/mpc_diag/summarize_test_comparison.py --out RUN
Only exact manifest jobs with the matching run fingerprint are accepted.
Incomplete runs retain seed-level progress but never produce final aggregates.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import mean, stdev


IDENTITY_FIELDS = ("id", "ensemble_seed", "variant", "split", "profile_index", "sumo_seed")
ENSEMBLE_SEEDS = (0, 1, 2)
TRAFFIC_METRICS = ("tts_veh_h", "episode_queue_mean", "episode_queue_max")
MEAN_METRICS = TRAFFIC_METRICS + ("mean_solve_s",)
TIMING_FIELDS = ("mean_solve_s", "p95_solve_s", "max_solve_s", "deadline_misses", "elapsed_s")


def _read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read valid JSON from {path}: {exc}") from exc


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _validate_manifest(manifest):
    fingerprint = manifest.get("fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint:
        raise ValueError("Manifest must contain a nonempty fingerprint")
    jobs = manifest.get("jobs")
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("Manifest jobs must be a nonempty list")
    ids, identities = set(), set()
    for job in jobs:
        if not isinstance(job, dict) or any(k not in job for k in IDENTITY_FIELDS):
            raise ValueError("Every manifest job must contain all identity fields")
        name = job["id"]
        if not isinstance(name, str) or not name or name in (".", "..") or Path(name).name != name:
            raise ValueError(f"Invalid job id: {name!r}")
        for field in ("ensemble_seed", "profile_index", "sumo_seed"):
            if type(job[field]) is not int:
                raise ValueError(f"Job {name}: {field} must be an integer")
        if job["ensemble_seed"] not in ENSEMBLE_SEEDS:
            raise ValueError(f"Job {name}: unexpected ensemble seed")
        if job["variant"] not in ("free", "blocks6") or job["split"] not in ("test", "ood"):
            raise ValueError(f"Job {name}: unexpected variant or split")
        identity = tuple(job[k] for k in IDENTITY_FIELDS[1:])
        if name in ids or identity in identities:
            raise ValueError(f"Duplicate manifest job id or identity: {name}")
        ids.add(name)
        identities.add(identity)
    return jobs, fingerprint


def _seed_summary(seed, jobs, results):
    expected = [job for job in jobs if job["ensemble_seed"] == seed]
    rows = [results[job["id"]] for job in expected if job["id"] in results]
    complete = bool(expected) and len(rows) == len(expected)
    values = {metric: mean([row["metrics"][metric] for row in rows]) for metric in TRAFFIC_METRICS} if rows else None
    timing = None
    if rows:
        values["mean_solve_s"] = mean(row["mean_solve_s"] for row in rows)
        timing = dict(mean_episode_p95_solve_s=mean(row["p95_solve_s"] for row in rows),
                      max_solve_s=max(row["max_solve_s"] for row in rows),
                      deadline_misses=sum(row["deadline_misses"] for row in rows),
                      summed_episode_elapsed_s=sum(row["elapsed_s"] for row in rows))
    return dict(ensemble_seed=seed, status="complete" if complete else "incomplete",
                expected_episodes=len(expected), completed_episodes=len(rows),
                means=values, timing=timing)


def summarize_run(out: Path, write: bool = True):
    """Return validated progress; aggregate only complete, matched three-seed groups."""
    out = Path(out)
    manifest = _read(out / "manifest.json")
    jobs, fingerprint = _validate_manifest(manifest)
    by_id = {job["id"]: job for job in jobs}
    results = {}
    for path in sorted((out / "episodes").glob("*/result.json")):
        name = path.parent.name
        if name not in by_id:
            raise ValueError(f"Unexpected completed result outside manifest: {path}")
        row, job = _read(path), by_id[name]
        for field, expected in job.items():
            if row.get(field) != expected or type(row.get(field)) is not type(expected):
                raise ValueError(f"Result {name}: {field} does not match manifest")
        if row.get("run_fingerprint") != fingerprint:
            raise ValueError(f"Result {name}: run_fingerprint does not match manifest")
        metrics = row.get("metrics")
        if not isinstance(metrics, dict):
            raise ValueError(f"Result {name}: missing metrics")
        for field in TRAFFIC_METRICS:
            _number(metrics.get(field), f"Result {name}: metrics.{field}")
        for field in TIMING_FIELDS:
            _number(row.get(field), f"Result {name}: {field}")
        if any(row[field] < 0 for field in TIMING_FIELDS):
            raise ValueError(f"Result {name}: timing/count values must be nonnegative")
        if row["deadline_misses"] != int(row["deadline_misses"]):
            raise ValueError(f"Result {name}: deadline_misses must be an integer count")
        results[name] = row

    groups = []
    for variant, split in sorted({(job["variant"], job["split"]) for job in jobs}):
        group_jobs = [job for job in jobs if job["variant"] == variant and job["split"] == split]
        # All seeds must evaluate exactly the same profile/SUMO-seed pairs.
        pairs = [{(job["profile_index"], job["sumo_seed"]) for job in group_jobs
                  if job["ensemble_seed"] == seed} for seed in ENSEMBLE_SEEDS]
        nonempty = [pair_set for pair_set in pairs if pair_set]
        if nonempty and any(pair_set != nonempty[0] for pair_set in nonempty[1:]):
            raise ValueError(f"{variant}/{split}: manifest episode pairs differ across ensemble seeds")
        seeds = [_seed_summary(seed, group_jobs, results) for seed in ENSEMBLE_SEEDS]
        complete = all(seed["status"] == "complete" for seed in seeds)
        aggregate = None
        if complete:
            aggregate = {metric: dict(mean=mean(seed["means"][metric] for seed in seeds),
                                      sd=stdev(seed["means"][metric] for seed in seeds))
                         for metric in MEAN_METRICS}
        groups.append(dict(variant=variant, split=split,
                           status="complete" if complete else "incomplete",
                           expected_episodes=len(group_jobs),
                           completed_episodes=sum(seed["completed_episodes"] for seed in seeds),
                           missing_manifest_seeds=[seed for seed, pair_set in zip(ENSEMBLE_SEEDS, pairs) if not pair_set],
                           per_seed=seeds, aggregate=aggregate))
    summary = dict(status="complete" if all(g["status"] == "complete" for g in groups) else "incomplete",
                   updated=datetime.now(timezone.utc).isoformat(), run_fingerprint=fingerprint,
                   expected_ensemble_seeds=list(ENSEMBLE_SEEDS),
                   expected_episodes=len(jobs), completed_episodes=len(results),
                   missing_job_ids=[job["id"] for job in jobs if job["id"] not in results],
                   aggregation="Episode means within each ensemble; mean and sample standard deviation (ddof=1) across three ensemble means. Incomplete groups have no aggregate.",
                   queue_statistics="One-second episode_queue_mean and episode_queue_max; maximum is averaged over episodes.",
                   groups=groups)
    if write:
        _write(out / "summary.json", json.dumps(summary, indent=2, allow_nan=False) + "\n")
        _write(out / "summary.md", render_markdown(summary))
    return summary


def _write(path, text):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def render_markdown(summary):
    lines = ["# Full remaining-horizon MPC test comparison", "",
             f"Status: **{summary['status']}**; {summary['completed_episodes']}/{summary['expected_episodes']} manifest episodes completed.", "",
             "Projected Adam, zero terminal cost. TTS is in veh h; lower is better. Final cells report mean ± sample standard deviation across ensemble seeds 0, 1, and 2.", "",
             "| Variant | Split | Episodes | TTS | Mean queue | Mean episode max queue | Mean solve time (s) |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for group in summary["groups"]:
        aggregate = group["aggregate"]
        values = ([f"{aggregate[key]['mean']:.2f} ± {aggregate[key]['sd']:.2f}" for key in MEAN_METRICS]
                  if aggregate else ["Incomplete"] * len(MEAN_METRICS))
        lines.append(f"| {group['variant']} | {group['split']} | {group['completed_episodes']}/{group['expected_episodes']} | " + " | ".join(values) + " |")
    lines += ["", "Queue statistics use one-second samples. Incomplete groups are not final results; seed-level means below are provisional until their episode counts are complete.", "",
              "| Variant | Split | Ensemble seed | Episodes | Status | TTS | Mean solve time (s) |",
              "|---|---|---:|---:|---|---:|---:|"]
    for group in summary["groups"]:
        for seed in group["per_seed"]:
            stats = seed["means"]
            tts, solve = (f"{stats['tts_veh_h']:.2f}", f"{stats['mean_solve_s']:.3f}") if stats else ("—", "—")
            lines.append(f"| {group['variant']} | {group['split']} | {seed['ensemble_seed']} | {seed['completed_episodes']}/{seed['expected_episodes']} | {seed['status']} | {tts} | {solve} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = summarize_run(args.out)
    print(f"{summary['status']}: {summary['completed_episodes']}/{summary['expected_episodes']} episodes; wrote {args.out / 'summary.json'} and summary.md")


if __name__ == "__main__":
    main()
