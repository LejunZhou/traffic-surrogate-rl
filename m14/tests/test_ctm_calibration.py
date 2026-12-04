"""Calibration protects held-out data and preserves causal physical model artifacts."""

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pytest

from surrogate.calibrate_ctm import _load_batch, _geometry, _subset, calibrate, validate_splits
from surrogate.ctm import CTMParams, CTMPlant


@pytest.fixture
def scenario():
    return {"network": {"highway_length_m": 500.0, "ramp_position_m": 300.0,
                        "ramp_length_m": 200.0, "ramp_speed_limit_mps": 16.67,
                        "speed_limit_mps": 30.0, "num_lanes": 1,
                        "acceleration_lane_length_m": 100.0},
            "simulation": {"duration_s": 180.0, "dt_ctrl_s": 30.0},
            "detectors": {"n_detectors": 4, "start_position_m": 100.0,
                          "spacing_m": 100.0, "jam_density_veh_km": 142.857},
            "demand": {"ramp_discharge_vph": 1200.0}}


def _store(tmp_path, scenario):
    root = tmp_path / "store"
    root.mkdir()
    params = {**asdict(CTMParams()), "free_flow_speed_kmph": 108.0,
              "jam_density_veh_km": 142.857, "merge_capacity_vph": 2100.0}
    plant = CTMPlant.from_scenario(scenario, params=params)
    entries = []
    for i in range(4):
        demand = np.array([[500, 1200, 2100, 2400, 1800, 1000]], dtype=float) + i * 20
        ramp = np.full_like(demand, 350.0 + i * 10)
        rho, flow = plant.rollout(demand, ramp)
        name = f"r0_{i}.npz"
        np.savez_compressed(root / name, mainline_demand=demand[0], ramp_inflow_vph=ramp[0],
                            density=rho[0].T, outflow_vph=flow[0],
                            x_grid=np.arange(1, 5) * 100.0, t_grid=np.arange(6) * 30.0,
                            meta=np.array(json.dumps({"highway_length_m": 500.0, "dt_ctrl_s": 30.0,
                                                      "ramp_position_m": 300.0, "example": i})))
        entries.append({"file": name, "round": 0})
    # The test file deliberately does not exist. Fit must not open/check its data.
    split = {"train": ["r0_0.npz", "r0_1.npz", "r0_2.npz"], "val": ["r0_3.npz"],
             "test": ["unreadable_test.npz"],
             "metadata": {"mean_density": 20.0, "std_density": 10.0, "rounds": [0]}}
    (root / "split_index.json").write_text(json.dumps(split))
    (root / "index.json").write_text(json.dumps({"entries": entries}))
    cfg = {"model": {"variant": "plain", "initial_params": params},
           "search": {"n_candidates": 3, "max_train_files": 2, "validation_shortlist": 2,
                      "batch_size": 2, "report_full_train": True,
                      "bounds": {"capacity_vph": [1700, 1900], "merge_capacity_vph": [1700, 1900]}}}
    return root, cfg


def test_calibration_recovers_known_candidate_and_never_opens_test(tmp_path, scenario):
    store, cfg = _store(tmp_path, scenario)
    out = tmp_path / "calibrated"
    manifest = calibrate(store, scenario, cfg, out, seed=12)
    report = json.loads((out / "calibration.json").read_text())
    assert report["selected_candidate"] == 0
    assert report["test_files_opened"] == 0 and not report["test_evaluated"]
    assert len(report["fit_files"]) == 2 and len(report["train_report_files"]) == 3
    assert report["val_metrics"]["selection_score"] < 1e-12
    assert report["train_metrics"]["cumulative_exit_mae_veh"] < 1e-12
    assert report["normalization"]["values"]["std_density"] == 10.0
    assert manifest["calibration"]["variant"] == "plain"
    loaded = CTMPlant.load(out)
    replay = loaded.rollout(np.full((1, 6), 1500.0), np.full((1, 6), 300.0))
    assert replay[0].shape == (1, 6, 4)
    candidates = [json.loads(line) for line in (out / "candidates.jsonl").read_text().splitlines()]
    assert len(candidates) == 3
    assert sum("val" in row for row in candidates) == 2
    with pytest.raises(FileExistsError):
        calibrate(store, scenario, cfg, out)


def test_calibration_is_seed_reproducible(tmp_path, scenario):
    store, cfg = _store(tmp_path, scenario)
    for name in ("first", "second"):
        calibrate(store, scenario, cfg, tmp_path / name, seed=41)
    a = json.loads((tmp_path / "first/calibration.json").read_text())
    b = json.loads((tmp_path / "second/calibration.json").read_text())
    for key in ("fit_files", "selected_candidate", "selected_params", "val_metrics"):
        assert a[key] == b[key]


def test_missing_validation_is_rejected_without_fallback(tmp_path, scenario):
    store, cfg = _store(tmp_path, scenario)
    path = store / "split_index.json"
    split = json.loads(path.read_text()); split["val"] = []
    path.write_text(json.dumps(split))
    with pytest.raises(ValueError, match="nonempty val"):
        calibrate(store, scenario, cfg, tmp_path / "out")


def test_split_overlap_detects_relative_absolute_alias(tmp_path, scenario):
    store, _ = _store(tmp_path, scenario)
    path = store / "split_index.json"
    split = json.loads(path.read_text()); split["test"] = [str(store / split["train"][0])]
    path.write_text(json.dumps(split))
    with pytest.raises(ValueError, match="overlapping"):
        validate_splits(store)


def test_detector_and_timing_mismatch_rejected(tmp_path, scenario):
    store, _ = _store(tmp_path, scenario)
    wrong = _geometry(scenario)
    wrong["x_grid_m"][0] = 90.0
    with pytest.raises(ValueError, match="x_grid"):
        _load_batch(store, ["r0_0.npz"], wrong)
    wrong = _geometry(scenario)
    wrong["dt_ctrl_s"] = 15.0
    with pytest.raises(ValueError, match="dt_ctrl_s"):
        _load_batch(store, ["r0_0.npz"], wrong)


def test_round_stratified_cap_preserves_new_rounds():
    files = [f"old{i}" for i in range(100)] + ["new1", "new2"]
    rounds = {name: 0 for name in files}; rounds.update(new1=1, new2=2)
    chosen = _subset(files, rounds, 6, seed=1)
    assert len(chosen) == 6 and "new1" in chosen and "new2" in chosen
    assert chosen == _subset(files, rounds, 6, seed=1)
    with pytest.raises(ValueError, match="cannot cover"):
        _subset(files, rounds, 2, seed=1)


def test_aggregation_requires_frozen_round_zero_normalization(tmp_path, scenario):
    store, cfg = _store(tmp_path, scenario)
    path = store / "split_index.json"
    split = json.loads(path.read_text()); split["metadata"]["rounds"] = [0, 1]
    path.write_text(json.dumps(split))
    with pytest.raises(ValueError, match="shared round-0"):
        calibrate(store, scenario, cfg, tmp_path / "out")


def test_capacity_drop_variant_is_explicit(tmp_path, scenario):
    store, cfg = _store(tmp_path, scenario)
    cfg["model"]["variant"] = "capacity_drop"
    cfg["search"]["n_candidates"] = 1
    out = tmp_path / "drop"
    manifest = calibrate(store, scenario, cfg, out)
    report = json.loads((out / "calibration.json").read_text())
    assert manifest["calibration"]["variant"] == "capacity_drop"
    assert report["selected_params"]["capacity_drop_fraction"] > 0


def test_both_variants_and_train_refinement_do_not_use_validation_feedback(tmp_path, scenario):
    store, cfg = _store(tmp_path, scenario)
    del cfg["model"]["variant"]
    cfg["model"]["variants"] = ["plain", "capacity_drop"]
    cfg["search"].update(n_candidates=8, local_refinement_candidates=4, validation_shortlist=2)
    calibrate(store, scenario, cfg, tmp_path / "before", seed=3)
    # Alter only validation labels. Training-based parameter proposals must remain identical.
    path = store / "r0_3.npz"
    with np.load(path) as data:
        arrays = {key: data[key] for key in data.files}
    arrays["density"] = arrays["density"] * 1.8
    arrays["outflow_vph"] = arrays["outflow_vph"] * 0.5
    np.savez_compressed(path, **arrays)
    calibrate(store, scenario, cfg, tmp_path / "after", seed=3)
    before = [json.loads(line) for line in (tmp_path / "before/candidates.jsonl").read_text().splitlines()]
    after = [json.loads(line) for line in (tmp_path / "after/candidates.jsonl").read_text().splitlines()]
    assert [row["params"] for row in before] == [row["params"] for row in after]
    assert [row["train"] for row in before] == [row["train"] for row in after]
    assert {row["variant"] for row in before if "val" in row} == {"plain", "capacity_drop"}
    assert sum(row["proposal_source"] == "train_only_local_refinement" for row in before) == 4
