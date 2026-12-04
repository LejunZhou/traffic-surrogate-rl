"""Frozen evaluation job coverage and resume guards."""
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

M14 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(M14/"scripts/mpc_diag"))
from run_test_comparison import make_jobs, options, settings, fingerprint, result_for


def test_complete_paper_protocol():
    manifest = json.loads((M14.parent / "colab/mpc_source_test_manifest.json").read_text())
    jobs = make_jobs(manifest["profiles"])
    assert jobs == manifest["jobs"]
    assert len(jobs) == len({j["id"] for j in jobs}) == 756
    groups = Counter((j["ensemble_seed"], j["variant"], j["split"]) for j in jobs)
    assert len(groups) == 12
    for (seed, variant, split), n in groups.items():
        assert seed in (0, 1, 2) and variant in ("free", "blocks6")
        assert n == (90 if split == "test" else 36)
    for a, b in zip(jobs[::2], jobs[1::2]):
        assert {a["variant"], b["variant"]} == {"free", "blocks6"}
        for key in ("ensemble_seed", "split", "profile_index", "sumo_seed"):
            assert a[key] == b[key]


def test_frozen_settings_match_requested_variants():
    a, b = options("free"), options("blocks6")
    assert a == dict(solver="projected_adam", horizon=120, terminal_weight=0., n_seg=0)
    assert b == dict(a, n_seg=6)
    assert settings()["budget_s"] == 1.
    assert settings()["workers"] == 3
    assert settings()["threads_per_worker"] == 1


def test_manifest_fingerprint_covers_protocol():
    a = dict(settings=settings(), jobs=[])
    before = fingerprint(a)
    a["fingerprint"] = before
    assert fingerprint(a) == before
    a["settings"]["terminal_weight"] = .5
    assert fingerprint(a) != before


def test_resume_checks_job_identity_and_run(tmp_path):
    job = dict(id="test", ensemble_seed=0, variant="free", split="test", profile_index=0, sumo_seed=100)
    manifest = {"fingerprint": "expected"}
    assert result_for(tmp_path, job, manifest) is None
    p = tmp_path/"episodes/test/result.json"
    p.parent.mkdir(parents=True)
    row = dict(**job, run_fingerprint="wrong", metrics=dict(tts_veh_h=1., episode_queue_mean=2., episode_queue_max=3.))
    p.write_text(json.dumps(row))
    with pytest.raises(AssertionError, match="Wrong run"):
        result_for(tmp_path, job, manifest)
    row["run_fingerprint"] = "expected"
    row["sumo_seed"] = 101
    p.write_text(json.dumps(row))
    with pytest.raises(AssertionError, match="Wrong job"):
        result_for(tmp_path, job, manifest)
    row["sumo_seed"] = 100
    p.write_text(json.dumps(row))
    with pytest.raises(AssertionError, match="Missing saved artifact"):
        result_for(tmp_path, job, manifest)
    (p.parent/"rollout.npz").write_bytes(b"test-placeholder")
    (p.parent/"trace.json").write_text("[]")
    assert result_for(tmp_path, job, manifest) == row
