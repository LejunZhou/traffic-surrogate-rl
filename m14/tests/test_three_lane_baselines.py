"""Three-lane detector units, aggregate CTM conservation and shared-grid gradient parity."""

import copy
import numpy as np
import pytest
import torch

from rl.sumo_env_wrapper import density_from_loops
from rl.reward import RewardWeights, reward_terms
from surrogate.deeponet import build_plant_model, PlantNormalisation
from surrogate.train_plant import predict_training_targets
from surrogate.dynamics import bounded
from surrogate.ctm import CTMPlant


def test_merge_selection_and_lane_units():
    # Through lane 0 carries the queue on ordinary links. Only the four-lane
    # acceleration link has a fourth lane to exclude (loop index zero).
    occ = [np.array([35.0, 10.0, 15.0]), np.array([90.0, 35.0, 10.0, 15.0])]
    z = np.zeros(2)
    rho, _, _ = density_from_loops(
        z,
        z,
        z,
        occ,
        1,
        1.0,
        "occupancy",
        5.0,
        5.0,
        143.0,
        merge_station_lanes="mainline",
        num_mainline_lanes=3,
    )
    np.testing.assert_allclose(rho, [40.0, 40.0])
    weights = RewardWeights(num_lanes=3, dx_km=0.1)
    r = reward_terms(rho, 4.0, 6000.0, weights, backlog_veh=2.0, dt_ctrl_s=30)
    assert r["on_road_veh"] == 24.0 and r["tts_step_veh_h"] == pytest.approx(30 / 120.0)
    norm = PlantNormalisation(20.0, 10.0, 6000.0, 2000.0, 6000.0, 9000.0)
    assert PlantNormalisation.from_dict(norm.to_dict()).outflow_clip_max == 9000.0
    assert bounded(torch.tensor([[0.0, 1.1]]), norm)[0, 1].item() == pytest.approx(1.1)


def test_three_lane_aggregate_conserves_mass_and_reports_lane_mean():
    from surrogate.ctm_residual import HybridCTM
    from test_ctm import scenario

    sc = scenario()
    one = CTMPlant(sc, {"capacity_vph": 2100.0, "merge_capacity_vph": 1950.0})
    three = copy.deepcopy(sc)
    three["network"]["num_lanes"] = 3
    three["demand"]["ramp_discharge_vph"] = 3 * one.ramp_capacity_vph
    three["ctm"] = {"lane_model": "aggregate"}
    params = {"capacity_vph": 6300.0, "merge_capacity_vph": 5850.0}
    agg = CTMPlant(three, params)
    states = [p.new_branch_cache(2) for p in (one, agg)]
    rng = np.random.default_rng(42)
    g = dict(
        x_grid_m=agg.x_grid,
        highway_length_m=agg.L,
        dt_ctrl_s=agg.dt,
        duration_s=agg.T,
        ramp_position_m=three["network"]["ramp_position_m"],
    )
    fast = HybridCTM(dict(model={"scenario": three, "params": params}, data={"geometry": g}))
    norm = PlantNormalisation(20.0, 12.0, 6000.0, 2000.0, 6000.0, 9000.0)
    fs = fast.initial(2)
    for _ in range(60):
        main = rng.uniform(1200, 2200, 2)
        ramp = rng.uniform(300, 900, 2)
        r, q = one.advance(states[0], main, ramp)
        rr, qq = agg.advance(states[1], 3 * main, 3 * ramp)
        nr, nq = fast.step_cached(
            fs,
            np.arange(2),
            np.column_stack([3 * main / norm.demand_scale, 3 * ramp / norm.inflow_scale]),
            norm,
        )
        np.testing.assert_allclose(r, rr, atol=1e-5)
        np.testing.assert_allclose(q * 3, qq, rtol=1e-6, atol=0.001)
        np.testing.assert_allclose(nr, rr, atol=3e-5)
        np.testing.assert_allclose(nq, qq, atol=0.001)
        np.testing.assert_allclose(states[1].conservation_error, 0.0, atol=1e-8)


def test_shared_grid_matches_direct_deeponet_gradients():
    torch.manual_seed(42)
    x = torch.tensor([0.25, 0.50, 0.75, 1.0])
    t = torch.arange(6) / 6
    tt, xx = torch.meshgrid(t, x, indexing="ij")
    m = build_plant_model(
        dict(
            branch=dict(type="gru", hidden=8, layers=1, latent_dim=5),
            trunk=dict(hidden_dim=10, layers=2, latent_dim=5),
        ),
        6,
    )
    cached = copy.deepcopy(m)
    cached._fit_grid = x, t, torch.stack([xx, tt], -1)
    k = torch.randint(6, (3, 11))
    i = torch.randint(3, (3, 11))
    ek = torch.arange(6).expand(3, -1)
    batch = dict(
        branch=torch.randn(3, 2, 6),
        query_k=k,
        query_xt=torch.stack([x[i], t[k]], -1),
        exit_k=ek,
        exit_xt=torch.stack([torch.ones_like(t[ek]), t[ek]], -1),
    )
    results = []
    for model in (m, cached):
        r, q = predict_training_targets(model, batch, "cpu")
        (r.square().mean() + q.square().mean()).backward()
        results.append((r, q, *[p.grad for p in model.parameters()]))
    for before, after in zip(*results):
        torch.testing.assert_close(before, after, atol=1e-6, rtol=1e-5)
