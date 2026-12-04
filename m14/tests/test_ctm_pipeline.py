"""Contracts preventing mismatched or leaking CTM experiment artifacts."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from run_ctm_baseline import atomic_json, prepare_request, rank_checkpoints, checked_final_rows, run_lock, sha
from surrogate.ctm import CTMPlant
from surrogate.deeponet import PlantNormalisation
from rl.surrogate_vec_env import SurrogateVecEnv
from utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_request_rejects_changed_settings_and_unknown_artifacts(tmp_path):
    request = {"calibration_seed": 0, "source": {"ctm.py": "abc"}}
    prepare_request(tmp_path, request, False)
    prepare_request(tmp_path, request, True)
    changed = copy.deepcopy(request)
    changed["source"]["ctm.py"] = "different"
    with pytest.raises(ValueError, match="changed"):
        prepare_request(tmp_path, changed, True)
    with pytest.raises(ValueError, match="resume"):
        prepare_request(tmp_path, request, False)
    unknown = tmp_path / "unknown"
    unknown.mkdir()
    (unknown / "policy.zip").write_text("keep me")
    with pytest.raises(ValueError, match="without a request"):
        prepare_request(unknown, request, True)
    assert (unknown / "policy.zip").read_text() == "keep me"


def test_checkpoint_selection_uses_surrogate_development_only(tmp_path):
    (tmp_path / "eval").mkdir()
    (tmp_path / "checkpoints").mkdir()
    np.savez(tmp_path / "eval/evaluations.npz", timesteps=[240, 480, 720],
             results=[[-4, -2], [-10, -2], [-1, -1]])
    for t in (240, 480):  # no checkpoint for the highest return => cannot select it
        (tmp_path / "checkpoints" / f"ppo_surrogate_{t}_steps.zip").touch()
    (tmp_path / "test.json").write_text('{"480": 1000000}')
    assert rank_checkpoints(tmp_path, 1)[0]["step"] == 240


def test_foreign_runtime_lock_requires_explicit_recovery(tmp_path):
    atomic_json(tmp_path / "driver.lock", {"host": "different-host", "pid": 1})
    with pytest.raises(RuntimeError, match="Another runtime"):
        with run_lock(tmp_path):
            pass
    with run_lock(tmp_path, recover_foreign=True):
        assert (tmp_path / "driver.lock").exists()
    assert len(list(tmp_path.glob("driver.lock.recovered_*"))) == 1


def test_report_rejects_changed_or_incomplete_episode_inventory(tmp_path, monkeypatch):
    import run_ctm_baseline as driver
    from types import SimpleNamespace
    policy = tmp_path / "policy.zip"
    policy.write_bytes(b"weights")
    state = {"policy": str(policy), "policy_sha256": sha(policy)}
    monkeypatch.setattr(driver, "load_set", lambda *_: [SimpleNamespace(set_name="test", index=3, sumo_seeds=[0, 1])])
    rows = [{"policy": str(policy), "profile_set": "test", "profile_index": 3, "sumo_seed": s,
             "purpose": "eval_test", "tts_veh_h": 42} for s in (0, 1)]
    path = tmp_path / "test.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    atomic_json(tmp_path / "test.summary.json", {"n": 2})
    marker = {"status": "complete", "output_sha256": sha(path), "summary_sha256": sha(tmp_path / "test.summary.json")}
    atomic_json(tmp_path / "test.request.json", marker)
    assert len(checked_final_rows(tmp_path, state, "test")) == 2
    path.write_text(json.dumps(rows[0]) + "\n")
    with pytest.raises(RuntimeError, match="modified"):
        checked_final_rows(tmp_path, state, "test")
    marker["output_sha256"] = sha(path)
    atomic_json(tmp_path / "test.request.json", marker)
    with pytest.raises(RuntimeError, match="inventory"):
        checked_final_rows(tmp_path, state, "test")


def test_ctm_environment_loads_and_autoresets_independent_rows(tmp_path):
    scenario = load_config(str(ROOT / "configs/scenario.yaml"))
    scenario["simulation"]["duration_s"] = 60
    plant = CTMPlant.from_scenario(scenario, norm=PlantNormalisation(15, 10))
    plant.save(tmp_path / "ctm")
    # DemandProfile loader accepts two explicit 30-second intervals.
    profile = {"set": "smoke", "index": 0, "dt_ctrl_s": 30, "block_min": 0.5,
               "mainline_vph_blocks": [1000, 1000], "ramp_vph_blocks": [200, 200]}
    atomic_json(tmp_path / "profiles.json", {"profiles": [profile]})
    cfg = {"project_root": str(ROOT), "plant_type": "ctm", "ensemble_dir": str(tmp_path / "ctm"),
           "n_envs": 2, "ensemble_mode": "mean", "profiles": {"set": str(tmp_path / "profiles.json")},
           "density_mean": 15, "density_std": 10, "reward": {"form": "tts", "warmup_s": 0}}
    env = SurrogateVecEnv(cfg)
    try:
        obs = env.reset()
        assert obs.shape == (2, 23)
        _, reward, done, info = env.step(np.array([[0.], [1.]], np.float32))
        assert not done.any() and np.isfinite(reward).all()
        assert info[0]["queue_length"] > info[1]["queue_length"]
        obs, reward, done, info = env.step(np.ones((2, 1), np.float32))
        assert done.all() and np.isfinite(obs).all()
        assert all("terminal_observation" in x for x in info)
        assert np.all(env._branch_cache.steps == 0)
        assert np.all(env._branch_cache.stored_vehicles == 0)
    finally:
        env.close()
