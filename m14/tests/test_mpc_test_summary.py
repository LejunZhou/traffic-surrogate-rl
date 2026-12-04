"""Final MPC summaries must preserve pairing, provenance and seed aggregation."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/mpc_diag"))
from summarize_test_comparison import summarize_run


def make_run(path, seeds=(0, 1, 2), completed_seeds=(0, 1, 2)):
    jobs = []
    for seed in seeds:
        for profile in (0, 1):
            job = dict(id=f"free_test_e{seed}_p{profile}_s100", ensemble_seed=seed,
                       variant="free", split="test", profile_index=profile, sumo_seed=100)
            jobs.append(job)
            if seed not in completed_seeds:
                continue
            row = dict(**job, run_fingerprint="frozen-run", metrics=dict(
                tts_veh_h=10 + 10 * seed + 10 * profile,
                episode_queue_mean=2 + seed, episode_queue_max=20 + seed,
                max_queue=999), mean_solve_s=1 + seed / 10,
                p95_solve_s=1.5, max_solve_s=2.0, deadline_misses=0, elapsed_s=125.)
            directory = path / "episodes" / job["id"]
            directory.mkdir(parents=True)
            (directory / "result.json").write_text(json.dumps(row))
    (path / "manifest.json").write_text(json.dumps(dict(fingerprint="frozen-run", jobs=jobs)))
    return jobs


def test_complete_aggregation_uses_seed_means_and_sample_sd(tmp_path):
    make_run(tmp_path)
    summary = summarize_run(tmp_path)
    aggregate = summary["groups"][0]["aggregate"]
    assert summary["status"] == "complete"
    assert aggregate["tts_veh_h"] == {"mean": 25., "sd": 10.}
    assert aggregate["mean_solve_s"]["mean"] == pytest.approx(1.1)
    assert aggregate["mean_solve_s"]["sd"] == pytest.approx(.1)
    assert (tmp_path / "summary.json").exists()
    assert "25.00 ± 10.00" in (tmp_path / "summary.md").read_text()


def test_queue_statistics_use_one_second_fields(tmp_path):
    make_run(tmp_path)
    summary = summarize_run(tmp_path, write=False)
    aggregate = summary["groups"][0]["aggregate"]
    assert aggregate["episode_queue_mean"] == {"mean": 3., "sd": 1.}
    assert aggregate["episode_queue_max"] == {"mean": 21., "sd": 1.}


def test_incomplete_missing_seed_has_no_final_aggregate(tmp_path):
    make_run(tmp_path, completed_seeds=(0, 1))
    summary = summarize_run(tmp_path)
    group = summary["groups"][0]
    assert summary["status"] == group["status"] == "incomplete"
    assert summary["completed_episodes"] == 4
    assert len(summary["missing_job_ids"]) == 2
    assert group["aggregate"] is None
    assert group["per_seed"][2]["means"] is None
    assert "Incomplete" in (tmp_path / "summary.md").read_text()


def test_seed_missing_from_manifest_cannot_appear_complete(tmp_path):
    make_run(tmp_path, seeds=(0, 1))
    summary = summarize_run(tmp_path, write=False)
    assert summary["status"] == "incomplete"
    assert summary["groups"][0]["missing_manifest_seeds"] == [2]
    assert summary["groups"][0]["aggregate"] is None


@pytest.mark.parametrize("field,value,match", [
    ("run_fingerprint", "other-run", "run_fingerprint"),
    ("profile_index", 999, "profile_index"),
    ("ensemble_seed", True, "ensemble_seed"),
])
def test_result_provenance_and_identity_rejected(tmp_path, field, value, match):
    jobs = make_run(tmp_path)
    path = tmp_path / "episodes" / jobs[0]["id"] / "result.json"
    row = json.loads(path.read_text())
    row[field] = value
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match=match):
        summarize_run(tmp_path)
    assert not (tmp_path / "summary.json").exists()


@pytest.mark.parametrize("change_id", [False, True])
def test_duplicate_job_id_or_identity_is_rejected(tmp_path, change_id):
    make_run(tmp_path)
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text())
    duplicate = dict(manifest["jobs"][0])
    if change_id:
        duplicate["id"] = "another-id-for-same-episode"
    manifest["jobs"].append(duplicate)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Duplicate"):
        summarize_run(tmp_path)


def test_unexpected_result_directory_is_rejected(tmp_path):
    make_run(tmp_path)
    directory = tmp_path / "episodes" / "not-in-manifest"
    directory.mkdir()
    (directory / "result.json").write_text("{}")
    with pytest.raises(ValueError, match="outside manifest"):
        summarize_run(tmp_path)


def test_missing_one_second_queue_cannot_fall_back_to_control_samples(tmp_path):
    jobs = make_run(tmp_path)
    path = tmp_path / "episodes" / jobs[0]["id"] / "result.json"
    row = json.loads(path.read_text())
    del row["metrics"]["episode_queue_max"]
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="episode_queue_max"):
        summarize_run(tmp_path)


def test_mismatched_profile_pairs_across_seeds_rejected(tmp_path):
    make_run(tmp_path, completed_seeds=())
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["jobs"][-1]["profile_index"] = 99
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="episode pairs differ"):
        summarize_run(tmp_path)
