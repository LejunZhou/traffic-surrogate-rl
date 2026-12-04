"""Physical and sequential-interface contracts for the CTM baseline."""

import copy

import numpy as np
import pytest

from surrogate.ctm import CTMParams, CTMPlant
from surrogate.deeponet import PlantNormalisation


def scenario(duration=600):
    return {"network": {"highway_length_m": 2000.0, "ramp_position_m": 1300.0,
                        "ramp_length_m": 200.0, "speed_limit_mps": 33.33,
                        "ramp_speed_limit_mps": 16.67, "acceleration_lane_length_m": 100.0,
                        "num_lanes": 1},
            "simulation": {"duration_s": duration, "dt_ctrl_s": 30},
            "detectors": {"n_detectors": 19, "spacing_m": 100.0,
                          "start_position_m": 100.0, "jam_density_veh_km": 142.857},
            "demand": {"ramp_discharge_vph": 1200.0}}


def test_conservation_nonnegative_and_congested_spillback():
    plant = CTMPlant(scenario(3600), {"merge_capacity_vph": 1700.0,
                                    "capacity_drop_fraction": 0.15})
    cache = plant.new_branch_cache(3)
    for _ in range(plant.K):
        rho, q = plant.advance(cache, [1000, 3200, 4000], [0, 1000, 1200])
        assert np.all(np.isfinite(rho)) and np.all(np.isfinite(q))
        assert np.all(cache.vehicles >= 0)
        assert np.all(cache.vehicles <= plant.params.jam_density_veh_km * plant.dx_km + 1e-9)
        assert np.all(cache.upstream_queue >= 0) and np.all(cache.ramp_queue >= 0)
        np.testing.assert_allclose(cache.conservation_error, 0, atol=1e-8)
    assert cache.upstream_queue[1] > 500
    assert cache.ramp_queue[1] > 0
    assert cache.dropped[1]
    assert not cache.dropped[0]


def test_free_flow_travel_and_steady_discharge():
    plant = CTMPlant(scenario(1200))
    rho, q = plant.rollout(np.full((1, plant.K), 1000.0), np.zeros((1, plant.K)))
    assert q[0, 0] == 0  # No instantaneous transfer across the 2 km road.
    np.testing.assert_allclose(q[0, -5:], 1000, rtol=1e-5)
    np.testing.assert_allclose(rho[0, -1], 1000 / plant.params.free_flow_speed_kmph, rtol=1e-5)


def test_ramp_transit_retains_vehicles_before_merge_and_drains():
    cfg = scenario(1200)
    cfg["network"]["ramp_length_m"] = 1000.0  # Travel exceeds one control interval.
    plant = CTMPlant(cfg)
    state = plant.new_branch_cache(1)
    plant.advance(state, [0], [1200])
    assert state.ramp_transit.sum() == pytest.approx(10.0)
    assert state.vehicles.sum() == 0
    assert state.cumulative_outflow[0] == 0
    for _ in range(plant.K - 1):
        plant.advance(state, [0], [0])
    assert state.cumulative_outflow[0] == pytest.approx(10.0, abs=1e-6)
    np.testing.assert_allclose(state.conservation_error, 0, atol=1e-9)


def test_future_history_is_not_visible_at_current_query():
    plant = CTMPlant(scenario())
    rng = np.random.default_rng(3)
    branch = rng.uniform(0.1, 0.7, (2, 2, plant.K)).astype(np.float32)
    query = np.array([4, 7])
    changed = branch.copy()
    for row, k in enumerate(query):
        # Even non-finite unknown future entries cannot affect a prefix query.
        changed[row, :, k + 1:] = np.nan
    a = plant.predict_step(branch, query, np.zeros(2, int))
    b = plant.predict_step(changed, query, np.zeros(2, int))
    for expected, actual in zip(a, b):
        np.testing.assert_array_equal(expected, actual)


def test_cached_full_reset_out_of_order_and_row_isolation():
    plant = CTMPlant(scenario(360))
    rng = np.random.default_rng(11)
    branch = rng.uniform(0.0, 0.7, (3, 2, plant.K)).astype(np.float32)
    full_rho, full_q = plant.predict_full(branch)
    state = plant.new_branch_cache(3)
    for k in range(plant.K):
        rho, q = plant.predict_step_cached(branch, np.full(3, k), np.zeros(3, int), state)
        np.testing.assert_allclose(rho, full_rho[0, :, :, k], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(q, full_q[0, :, k], rtol=1e-6, atol=1e-6)
    preserved = {name: val[1:].copy() for name, val in vars(state).items()}
    state.reset_rows([0])
    for name, expected in preserved.items():
        np.testing.assert_array_equal(getattr(state, name)[1:], expected)
    assert state.stored_vehicles[0] == 0 and state.steps[0] == 0
    query = np.array([0, 3, 8])
    actual = plant.predict_step_cached(branch, query, np.zeros(3, int), state)
    expected = plant.predict_step(branch, query, np.zeros(3, int))
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a, b)
    # Reading row 0 never borrows state from its congested neighbours.
    single = plant.predict_step(branch[:1], query[:1], np.zeros(1, int))
    for a, b in zip(actual, single):
        np.testing.assert_array_equal(a[:1], b)


def test_capacity_drop_is_optional_hysteretic_and_recoverable():
    params = {"capacity_drop_fraction": 0.2, "capacity_drop_on_density": 40,
              "capacity_drop_off_density": 25}
    dropped = CTMPlant(scenario(), params)
    plain = CTMPlant(scenario(), {**params, "capacity_drop_fraction": 0.0})
    state, reference = dropped.new_branch_cache(1), plain.new_branch_cache(1)
    state.vehicles[:, :dropped.bottleneck_cell] = 50 * dropped.dx_km
    state.vehicles[:, dropped.bottleneck_cell:] = 10 * dropped.dx_km
    reference.vehicles[:] = state.vehicles
    state.cumulative_offered[:] = state.stored_vehicles
    reference.cumulative_offered[:] = reference.stored_vehicles
    dropped.advance(state, [2200], [0])
    plain.advance(reference, [2200], [0])
    assert state.dropped[0]
    assert not reference.dropped[0]
    assert not np.allclose(state.vehicles, reference.vehicles)
    for _ in range(50):
        dropped.advance(state, [0], [0])
    assert not state.dropped[0]
    np.testing.assert_allclose(state.conservation_error, 0, atol=1e-8)


def test_manifest_roundtrip_and_members(tmp_path):
    original = CTMPlant(scenario(), {"capacity_drop_fraction": 0.1}, PlantNormalisation(17, 8, 2600, 1400, 2700))
    path = original.save(tmp_path / "model.json")
    loaded = CTMPlant.load(path)
    assert loaded.to_manifest() == original.to_manifest()
    branch = np.ones((1, 2, original.K), np.float32) * 0.4
    for actual, expected in zip(loaded.predict_full(branch), original.predict_full(branch)):
        np.testing.assert_array_equal(actual, expected)
    original.save(tmp_path / "directory")
    assert CTMPlant.load(tmp_path / "directory").M == 1
    with pytest.raises(ValueError, match="member"):
        original.predict_step(branch, np.array([0]), np.array([1]))


def test_geometry_cfl_and_invalid_inputs():
    plant = CTMPlant(scenario())
    assert plant.substep_s <= plant.dx_km / max(plant.params.free_flow_speed_kmph,
                                              plant.params.backward_wave_speed_kmph) * 3600 + 1e-12
    assert 0 <= plant.effective_ramp_travel_s - plant.ramp_travel_s < plant.substep_s
    cfg = copy.deepcopy(scenario())
    cfg["network"]["num_lanes"] = 3
    with pytest.raises(ValueError, match="one mainline"):
        CTMPlant(cfg)
    with pytest.raises(ValueError, match="cell boundary"):
        CTMPlant(scenario(), {"cell_length_m": 200})
    with pytest.raises(ValueError, match="nonnegative"):
        plant.advance(plant.new_branch_cache(1), [-1], [0])
    with pytest.raises(ValueError, match="threshold"):
        CTMParams(capacity_drop_on_density=20, capacity_drop_off_density=40)
