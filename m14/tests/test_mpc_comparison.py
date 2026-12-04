"""Check solver feasibility, incumbent retention, and shrinking-horizon starts."""
import sys
from pathlib import Path
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts/mpc_diag"))
from comparison_mpc import ComparisonMPC


class QuadraticMPC(ComparisonMPC):
    def __init__(self, solver, budget=10., iterations=60, target=0.2):
        # Isolate optimizer behavior from neural-model error and SUMO.
        self.solver, self.budget_s = solver, budget
        self.max_iterations, self.solver_seed = iterations, 19
        self.n_seg, self.H, self.K = 2, 6, 6
        self.dt, self.lr, self.sigma0 = 30., 0.1, 0.3
        self.pop, self.elites = 32, 8
        self.target = target
        self.u_prev = None
        self.trace = []

    def snapshot(self, k):
        return {"k": k}

    def _prepare(self, k):
        return {"H": self.H-k, "k": k}

    def _cost(self, u, P):
        return ((u-self.target)**2).sum(1), torch.zeros((len(u), 1))

    def _plant_cost(self, u, P, return_fields=False):
        cost, rho = self._cost(u, P)
        return cost, rho, {"q_out": torch.zeros_like(u)}


@pytest.mark.parametrize("solver", ["projected_adam", "lbfgsb", "cem"])
def test_bounded_quadratic_optimization(solver):
    c = QuadraticMPC(solver)
    u = c._solve(0)
    row = c.trace[-1]
    assert 0 <= u <= 1 and row["feasible"]
    assert row["best_cost"] < row["initial_cost"]
    assert row["best_cost"] < 0.002
    assert np.all(np.diff([x["cost"] for x in row["curve"]]) < 0)


@pytest.mark.parametrize("solver", ["projected_adam", "lbfgsb", "cem"])
def test_zero_budget_retains_feasible_start(solver):
    c = QuadraticMPC(solver, budget=0.)
    assert c._solve(0) == pytest.approx(0.3)
    assert c.trace[-1]["best_cost"] == c.trace[-1]["initial_cost"]
    assert c.trace[-1]["budget_overrun_s"] > 0


def test_cem_fixed_iterations_reproducible():
    a, b = QuadraticMPC("cem", iterations=3), QuadraticMPC("cem", iterations=3)
    assert a._solve(0) == b._solve(0)
    assert a.trace[-1]["plan"] == b.trace[-1]["plan"]


def test_shrinking_horizon_warm_start():
    c = QuadraticMPC("cem")
    c.u_prev = torch.tensor([0., .2, .4, .6, .8, 1.])
    idx, starts = c._starts({"H": 3})
    assert starts[0].tolist() == pytest.approx([.3, .6])
    assert starts[:, idx].shape == (4, 3)


@pytest.mark.parametrize("solver", ["projected_adam", "lbfgsb", "cem"])
def test_boundary_optimum_remains_feasible(solver):
    c = QuadraticMPC(solver, target=-1.)
    assert c._solve(0) == pytest.approx(0., abs=1e-3)
    assert c.trace[-1]["feasible"]


def test_remaining_terminal_suite_changes_only_terminal_weight():
    from types import SimpleNamespace
    from run_comparison import variants
    zero = variants(SimpleNamespace(suite="remaining_zero"))
    terminal = variants(SimpleNamespace(suite="remaining_terminal"))
    assert len(zero) == len(terminal) == 6
    assert {v["solver"] for v in terminal} == {"projected_adam", "lbfgsb", "cem"}
    assert {v["n_seg"] for v in terminal} == {0, 6}
    for a, b in zip(zero, terminal):
        assert a["terminal_weight"] == 0.0
        assert b["terminal_weight"] == 0.5
        assert a["horizon"] == b["horizon"] == 120
        assert {k: v for k, v in a.items() if k not in ("name", "terminal_weight")} == {
            k: v for k, v in b.items() if k not in ("name", "terminal_weight")}
