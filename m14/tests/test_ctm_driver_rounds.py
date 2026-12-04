"""Adaptive study integrity across an interruption between two PPO rounds.

The expensive PPO/SUMO/calibration calls are faked; store isolation, checkpoint
ranking, policy selection, manifests, ledgers, and resume bookkeeping are real.
"""

import copy
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

import run_ctm_baseline as driver
from sumo_env.rollout_store import RolloutStore
from surrogate.ctm import CTMPlant
from surrogate.deeponet import PlantNormalisation
from utils.ledger import Ledger


def _policy(path, steps, identity):
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w") as archive:
        archive.writestr("data", json.dumps({"num_timesteps": steps, "identity": identity}))


def _trajectory(path, meta, scale=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, density=np.arange(24, dtype=float).reshape(4, 6) * scale,
                        outflow_vph=np.full(6, 700 * scale), meta=json.dumps(meta))


def _snapshot(root):
    return {str(path.relative_to(root)): path.read_bytes() for path in root.rglob("*") if path.is_file()}


def test_adaptation_resume_preserves_data_selection_and_full_cost(tmp_path, monkeypatch):
    scenario = {"network": {"highway_length_m": 500.0, "ramp_position_m": 300.0,
                             "ramp_length_m": 200.0, "ramp_speed_limit_mps": 16.67,
                             "speed_limit_mps": 30.0, "num_lanes": 1,
                             "acceleration_lane_length_m": 100.0},
                "simulation": {"duration_s": 180.0, "dt_ctrl_s": 30.0},
                "detectors": {"n_detectors": 4, "start_position_m": 100.0,
                              "spacing_m": 100.0, "jam_density_veh_km": 142.857},
                "demand": {"ramp_discharge_vph": 1200.0}}
    base = RolloutStore(tmp_path / "round0")
    for i, split in enumerate(("train", "val", "test")):
        meta = {"round": 0, "controller": {"type": "initial"},
                "profile": {"set": f"original_{split}", "index": i}}
        path = base.root / f"r0_{split}.npz"
        if split == "test":
            # Adaptive orchestration must neither open nor append held-out data.
            path.write_bytes(b"deliberately unreadable held-out test trajectory")
        else:
            _trajectory(path, meta)
        base.add(path, meta, split=split)
    base.save_index()
    initial_split = base.write_split_index()
    original_bytes = _snapshot(base.root)
    fixed_norm = PlantNormalisation(initial_split["metadata"]["mean_density"],
                                    initial_split["metadata"]["std_density"])
    out = tmp_path / "study"
    initial_model = CTMPlant(scenario, norm=fixed_norm)
    initial_model.save(out / "calibration")
    args = driver.parser().parse_args(["--store", str(base.root), "--out", str(out),
                                      "--rounds", "2", "--steps", "240", "--top-k", "2",
                                      "--seeds", "7", "--stop-patience", "2"])
    profiles = [object(), object()]
    profile_requests, trained, evaluated, calibrated = [], [], [], []
    interrupt_round_two = [True]

    def load_profiles(name, root):
        profile_requests.append(name)
        assert name == "val", "training must never request final test/OOD profiles"
        return profiles

    def fake_ppo(args, cfg, run, out):
        round_id = int(run.name.removeprefix("ppo_r"))
        trained.append((round_id, copy.deepcopy(cfg)))
        if round_id == 2 and interrupt_round_two[0]:
            interrupt_round_two[0] = False
            raise RuntimeError("simulated runtime interruption between completed rounds")
        for step in (120, 240):
            _policy(run / "checkpoints" / f"rl_model_{step}_steps.zip", step, f"round{round_id}:step{step}")
        # The first candidate wins on the surrogate; SUMO can choose otherwise.
        (run / "eval").mkdir()
        np.savez(run / "eval/evaluations.npz", timesteps=[120, 240], results=[[100, 100], [90, 90]])
        actual_steps = {1: 256, 2: 384}[round_id]
        _policy(run / "final_model.zip", actual_steps, f"final-round{round_id}")

    def fake_sumo(policies, requested_profiles, env, out_jsonl, **kwargs):
        assert requested_profiles is profiles
        assert kwargs["purpose"] == "aggregation"
        round_id = kwargs["round_index"]
        evaluated.append(round_id)
        scores = {1: [-60.0, -40.0], 2: [-50.0, -55.0]}[round_id]
        result, stats = [], {}
        ledger = Ledger(kwargs["study"], ledger_dir=tmp_path / "ledgers")
        for candidate, policy in enumerate(policies):
            stats[policy] = {"mean": scores[candidate], "n_catastrophic": 0}
            for profile_id in range(len(profiles)):
                meta = {"profile": {"set": "val", "index": profile_id}, "sumo_seed": 10000 + profile_id}
                path = kwargs["save_rollouts_dir"] / f"candidate{candidate}_profile{profile_id}.npz"
                _trajectory(path, meta, scale=1 + round_id + candidate)
                result.append({"path": str(path), "meta": meta})
                ledger.log(round_id, "aggregation", "val", profile_id, 10000 + profile_id,
                           policy, scores[candidate], False, wall_s=1.0)
        return {"summary": {"policies": stats}, "results": result}

    def fake_calibration(args, store, output, previous=None):
        saved = RolloutStore(store)
        round_id = int(output.name.removeprefix("ctm_r"))
        calibrated.append((round_id, Path(previous), copy.deepcopy(saved.entries)))
        prior = CTMPlant.load(previous)
        assert prior.norm.to_dict() == fixed_norm.to_dict()
        # Produce a distinct physical model each round so the next warm start
        # cannot accidentally keep training in the initial calibration.
        params = dict(prior.manifest["params"])
        params["merge_capacity_vph"] -= 100
        plant = CTMPlant(scenario, params=params, norm=fixed_norm)
        plant.save(output)
        return plant

    monkeypatch.setattr(driver, "load_set", load_profiles)
    monkeypatch.setattr(driver, "train_round", fake_ppo)
    monkeypatch.setattr(driver, "evaluate_on_profiles", fake_sumo)
    monkeypatch.setattr(driver, "calibrate_model", fake_calibration)
    monkeypatch.setattr(driver, "sumo_config", lambda *_args: {})
    monkeypatch.setattr(driver, "Ledger", lambda study, root: Ledger(study, ledger_dir=tmp_path / "ledgers"))

    with pytest.raises(RuntimeError, match="simulated runtime interruption"):
        driver.train_seed(args, 7, out)
    directory = out / "seed_7"
    assert len(json.loads((directory / "rounds.json").read_text())) == 1
    assert not (directory / "complete.json").exists()

    state = driver.train_seed(args, 7, out)
    assert evaluated == [1, 2]  # completed development episodes are never repeated
    assert [row[0] for row in calibrated] == [1, 2]
    assert [row[0] for row in trained] == [1, 2, 2]
    assert set(profile_requests) == {"val"}
    first_cfg, resumed_cfg = trained[0][1], trained[-1][1]
    assert "init_policy" not in first_cfg["training"]
    assert first_cfg["env"]["ensemble_dir"] == str(out / "calibration")
    assert resumed_cfg["env"]["ensemble_dir"] == str(directory / "ctm_r1")
    assert resumed_cfg["training"]["init_policy"] == str(directory / "selected_r1.zip")
    assert [first_cfg["training"]["seed"], resumed_cfg["training"]["seed"]] == [7, 107]
    assert [entry[1] for entry in calibrated] == [out / "calibration", directory / "ctm_r1"]

    # Round 1's second candidate beats both candidates from the completed
    # second round. Neither latest-round nor surrogate-ranking selection wins.
    expected = directory / "ppo_r1/checkpoints/rl_model_240_steps.zip"
    assert (directory / "policy.zip").read_bytes() == expected.read_bytes()
    assert state["selected_round"] == 1 and state["completed_rounds"] == 2
    assert state["selected_policy_training_model"] == str(out / "calibration")
    assert state["normalization"] == fixed_norm.to_dict()
    assert (directory / "zero_shot.zip").read_bytes() != expected.read_bytes()
    assert state["training_sumo_episodes"] == 3 + 2 * 2 * 2
    assert state["ppo_steps_actual"] == 256 + 384
    rows = json.loads((directory / "rounds.json").read_text())
    assert [row["cumulative_sumo_episodes"] for row in rows] == [7, 11]

    for round_id, _, entries in calibrated:
        added = [entry for entry in entries if entry["round"] > 0]
        assert len(added) == round_id * 4
        assert all(entry["split"] == "train" and entry["profile_set"] == "val" for entry in added)
        assert len({entry["file"] for entry in entries}) == len(entries)
    fork = RolloutStore(directory / "store")
    assert set(fork.files("val")) == {str(base.root / "r0_val.npz")}
    assert set(fork.files("test")) == {str(base.root / "r0_test.npz")}
    assert _snapshot(base.root) == original_bytes

    calls_before = (len(trained), len(evaluated), len(calibrated))
    artifacts_before = _snapshot(out)
    assert driver.train_seed(args, 7, out) == state
    assert (len(trained), len(evaluated), len(calibrated)) == calls_before
    assert _snapshot(out) == artifacts_before
