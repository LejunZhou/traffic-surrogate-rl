"""Per-lane density must count vehicles across all lanes in the MPC objective."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rl.reward import RewardWeights
from rl.surrogate_mpc import SurrogateMPC


class LinearDensity(torch.nn.Module):
    def branch(self, boundaries):
        return boundaries[:, 1, :].unsqueeze(-1)

    def combine(self, branch, trunk):
        density = 25.0 * branch.squeeze(-1)
        return density, torch.zeros_like(density)


@pytest.mark.parametrize("lanes,opens_meter", [(1, True), (3, False)])
def test_lane_inventory_changes_metering_incentive(lanes, opens_meter):
    # Releasing 10u vehicles adds 5u vehicles to the two detector cells per lane.
    # With no upstream backlog and a nonempty ramp the optimal direction changes at two lanes.
    norm = SimpleNamespace(demand_scale=5000, inflow_scale=1200, flow_scale=5000,
                           z_to_density=lambda density: density)
    ensemble = SimpleNamespace(dt=30, K=1, Nx=2, M=1, x_grid=np.array([100, 200]), norm=norm,
                               tables=[torch.zeros(1, 3, 2)], members=[LinearDensity()])
    weights = RewardWeights.from_config({"form": "tts", "num_lanes": lanes})
    planner = SurrogateMPC(ensemble, weights, horizon=1, iters=3, terminal_weight=0)
    planner.reset(SimpleNamespace(mainline_profile=[0], ramp_profile=[0]))
    action = planner(None, {"queue_after": 100})[0]
    assert (action > 0.5) == opens_meter
    assert abs(action - 0.5) > 0.05
