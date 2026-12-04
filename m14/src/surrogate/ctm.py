"""Conservative, calibrated LWR/CTM plant for the M14 surrogate interface.

The finite-volume model has capacity-capped triangular demand/supply, an open
downstream boundary, an upstream waiting queue, and an internal on-ramp merge.
Released ramp vehicles traverse a FIFO delay before a receiving-constrained
merge reservoir. Optional hysteretic capacity drop is a modelling extension,
not a claim that a particular drop law has been measured in SUMO.

Density outputs are interval averages interpolated from cell centres to the
configured detector positions. They approximate the occupancy-based SUMO
measurement; calibration must assess that approximation. ``rollout`` accepts
physical boundary rates. The prediction adapter accepts the same normalized
history as DeepONet and reads only the requested input prefix.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import copy
import json
from pathlib import Path

import numpy as np

from surrogate.deeponet import PlantNormalisation


@dataclass(frozen=True)
class CTMParams:
    free_flow_speed_kmph: float = 120.0
    backward_wave_speed_kmph: float = 20.0
    jam_density_veh_km: float = 142.857
    capacity_vph: float = 2400.0
    merge_capacity_vph: float = 2400.0
    ramp_priority: float = 0.25
    capacity_drop_fraction: float = 0.0
    capacity_drop_on_density: float = 40.0
    capacity_drop_off_density: float = 25.0
    cell_length_m: float = 100.0

    def __post_init__(self):
        if not all(np.isfinite(v) for v in asdict(self).values()):
            raise ValueError("CTM parameters must be finite")
        for key in ("free_flow_speed_kmph", "backward_wave_speed_kmph", "jam_density_veh_km",
                    "capacity_vph", "merge_capacity_vph", "cell_length_m"):
            if getattr(self, key) <= 0:
                raise ValueError(f"{key} must be positive")
        if not 0 < self.ramp_priority < 1:
            raise ValueError("ramp_priority must lie strictly between zero and one")
        if not 0 <= self.capacity_drop_fraction < 1:
            raise ValueError("capacity_drop_fraction must lie in [0, 1)")
        if not 0 <= self.capacity_drop_off_density < self.capacity_drop_on_density <= self.jam_density_veh_km:
            raise ValueError("capacity-drop thresholds must satisfy 0 <= off < on <= jam density")


class CTMState:
    """Independent state for each vector-environment row; all masses are vehicles."""

    def __init__(self, n_rows: int, n_cells: int, delay_steps: int):
        self.vehicles = np.zeros((n_rows, n_cells), dtype=np.float64)
        self.upstream_queue = np.zeros(n_rows, dtype=np.float64)
        self.ramp_queue = np.zeros(n_rows, dtype=np.float64)
        self.ramp_transit = np.zeros((n_rows, delay_steps), dtype=np.float64)
        self.dropped = np.zeros(n_rows, dtype=bool)
        self.cumulative_offered = np.zeros(n_rows, dtype=np.float64)
        self.cumulative_outflow = np.zeros(n_rows, dtype=np.float64)
        self.steps = np.zeros(n_rows, dtype=np.int64)

    def reset_rows(self, rows):
        rows = np.atleast_1d(np.asarray(rows, dtype=np.int64))
        for value in vars(self).values():
            value[rows] = 0

    @property
    def stored_vehicles(self):
        return self.vehicles.sum(1) + self.upstream_queue + self.ramp_queue + self.ramp_transit.sum(1)

    @property
    def conservation_error(self):
        return self.cumulative_offered - self.cumulative_outflow - self.stored_vehicles


class CTMPlant:
    """A one-member physics plant implementing the DeepONet environment contract."""

    M = 1

    def __init__(self, scenario: dict, params: CTMParams | dict | None = None,
                 norm: PlantNormalisation | None = None):
        self.scenario = copy.deepcopy(scenario)
        net, sim, det = (self.scenario[key] for key in ("network", "simulation", "detectors"))
        demand = self.scenario.get("demand", {})
        self.lanes = int(net.get("num_lanes", 1))
        if self.lanes < 1 or (self.lanes != 1 and scenario.get("ctm", {}).get("lane_model") != "aggregate"):
            raise ValueError("use one mainline lane or explicitly select the aggregate multi-lane CTM")
        if params is None or isinstance(params, dict):
            defaults = {"free_flow_speed_kmph": float(net["speed_limit_mps"]) * 3.6,
                        "jam_density_veh_km": float(det.get("jam_density_veh_km", 142.857))}
            defaults.update(params or {})
            params = CTMParams(**defaults)
        self.params = params
        self.norm = norm or PlantNormalisation(20.0, 12.0)
        self.L = float(net["highway_length_m"])
        self.T = float(sim["duration_s"])
        self.dt = float(sim["dt_ctrl_s"])
        if min(self.L, self.T, self.dt) <= 0:
            raise ValueError("geometry and simulation durations must be positive")
        self.K = int(round(self.T / self.dt))
        if self.K < 1 or not np.isclose(self.K * self.dt, self.T):
            raise ValueError("duration_s must be divisible by dt_ctrl_s")
        self.n_cells = int(round(self.L / params.cell_length_m))
        if self.n_cells < 2 or not np.isclose(self.n_cells * params.cell_length_m, self.L):
            raise ValueError("highway_length_m must be divisible by cell_length_m")
        self.dx_km = params.cell_length_m / 1000.0
        self.cell_centres = (np.arange(self.n_cells) + 0.5) * params.cell_length_m
        self.x_grid = (float(det.get("start_position_m", 2 * det["spacing_m"]))
                       + np.arange(int(det["n_detectors"])) * float(det["spacing_m"]))
        self.Nx = len(self.x_grid)
        if self.Nx < 1 or np.any(self.x_grid < 0) or np.any(self.x_grid > self.L):
            raise ValueError("detector positions must lie on the corridor")
        self.merge_cell = self._boundary_index(float(net["ramp_position_m"]), "ramp_position_m")
        if not 0 < self.merge_cell < self.n_cells:
            raise ValueError("on-ramp must join at an internal cell boundary")
        bottleneck_m = float(net["ramp_position_m"]) + float(net.get("acceleration_lane_length_m", 0))
        self.bottleneck_cell = self._boundary_index(bottleneck_m, "merge plus acceleration lane length")
        if not self.merge_cell <= self.bottleneck_cell <= self.n_cells:
            raise ValueError("acceleration lane must end on the corridor")
        self.ramp_capacity_vph = float(demand.get("ramp_discharge_vph", 1200.0))
        ramp_speed = float(net.get("ramp_speed_limit_mps", net["speed_limit_mps"]))
        ramp_length = float(net.get("ramp_length_m", 0))
        if self.ramp_capacity_vph <= 0 or ramp_speed <= 0 or ramp_length < 0:
            raise ValueError("ramp capacity/speed must be positive and length nonnegative")
        self.ramp_travel_s = ramp_length / ramp_speed
        cfl_s = 3600 * self.dx_km / max(params.free_flow_speed_kmph, params.backward_wave_speed_kmph)
        self.substeps = max(1, int(np.ceil(self.dt / cfl_s)))
        self.substep_s = self.dt / self.substeps
        self.delay_steps = int(np.ceil(self.ramp_travel_s / self.substep_s))
        # Fixed delay is rounded upward by less than one solver substep.
        self.effective_ramp_travel_s = self.delay_steps * self.substep_s
        self.config = {"model": {"type": "ctm"}, "params": asdict(params)}
        self.manifest = self.to_manifest()
        # Linear observation map from cell averages to detector locations.
        self._observation = np.stack([np.interp(self.x_grid, self.cell_centres, row)
                                      for row in np.eye(self.n_cells)], axis=0)

    def _boundary_index(self, x_m, label):
        index = int(round(x_m / self.params.cell_length_m))
        if not np.isclose(index * self.params.cell_length_m, x_m):
            raise ValueError(f"{label} must align with a CTM cell boundary")
        return index

    @classmethod
    def from_scenario(cls, scenario, params=None, norm=None):
        return cls(scenario, params, norm)

    def to_manifest(self):
        return {"model_family": "ctm", "format_version": 1, "scenario": copy.deepcopy(self.scenario),
                "params": asdict(self.params), "normalization": self.norm.to_dict(),
                "variant": "ctm_capacity_drop" if self.params.capacity_drop_fraction else "ctm_plain"}

    def save(self, path):
        path = Path(path)
        if path.suffix.lower() != ".json":
            path = path / "manifest.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_manifest(), indent=2) + "\n")
        return path

    @classmethod
    def load(cls, path, device="cpu", members=None):
        if members is not None and list(members) != [0]:
            raise ValueError("CTMPlant has only member 0")
        path = Path(path)
        if path.is_dir():
            path = path / "manifest.json"
        manifest = json.loads(path.read_text())
        if "model" in manifest and isinstance(manifest["model"], str) and "scenario" not in manifest:
            return cls.load(path.parent / manifest["model"], device=device, members=members)
        if manifest.get("model_family") != "ctm" or manifest.get("format_version") != 1:
            raise ValueError("unsupported CTM model manifest")
        plant = cls(manifest["scenario"], manifest["params"], PlantNormalisation.from_dict(manifest["normalization"]))
        plant.manifest = manifest
        return plant

    def new_branch_cache(self, n):
        if int(n) < 1:
            raise ValueError("cache must contain at least one row")
        return CTMState(int(n), self.n_cells, self.delay_steps)

    def advance(self, state: CTMState, mainline_vph, ramp_inflow_vph, rows=None):
        """Advance selected rows one control interval; return physical rho, q_out.

        State queues are latent plant masses, separate from the analytic meter
        queue in SurrogateVecEnv. No vehicle can enter a full receiving cell.
        """
        rows = np.arange(len(state.steps)) if rows is None else np.asarray(rows, dtype=np.int64)
        main, ramp = np.broadcast_arrays(np.asarray(mainline_vph, dtype=np.float64),
                                         np.asarray(ramp_inflow_vph, dtype=np.float64))
        main, ramp = np.broadcast_to(main, (len(rows),)), np.broadcast_to(ramp, (len(rows),))
        if np.any(~np.isfinite(main)) or np.any(~np.isfinite(ramp)) or np.any(main < 0) or np.any(ramp < 0):
            raise ValueError("boundary rates must be finite and nonnegative")
        p = self.params
        dh = self.substep_s / 3600.0
        vehicles = state.vehicles[rows].copy()
        upstream = state.upstream_queue[rows].copy()
        waiting = state.ramp_queue[rows].copy()
        transit = state.ramp_transit[rows].copy()
        dropped = state.dropped[rows].copy()
        density_sum = np.zeros_like(vehicles)
        exit_count = np.zeros(len(rows))
        for _ in range(self.substeps):
            before = vehicles / self.dx_km
            if self.delay_steps:
                waiting += transit[:, 0]
                transit[:, :-1] = transit[:, 1:]
                transit[:, -1] = ramp * dh
            else:
                waiting += ramp * dh
            upstream += main * dh
            send = np.minimum(p.free_flow_speed_kmph * before, p.capacity_vph)
            receive = np.minimum(p.backward_wave_speed_kmph * np.maximum(self.lanes * p.jam_density_veh_km - before, 0), p.capacity_vph)
            # Merge congestion can start in the approach cell while the short
            # acceleration section remains free. Observe that whole approach
            # region rather than only the final acceleration cell.
            observed = before[:, self.merge_cell - 1:max(self.merge_cell, self.bottleneck_cell)].max(axis=1) / self.lanes
            if p.capacity_drop_fraction:
                dropped = np.where(observed >= p.capacity_drop_on_density, True,
                                   np.where(observed <= p.capacity_drop_off_density, False, dropped))
            bottleneck_capacity = p.merge_capacity_vph * (1 - p.capacity_drop_fraction * dropped)
            flows = np.zeros((len(rows), self.n_cells + 1))
            flows[:, 0] = np.minimum(upstream / dh, receive[:, 0])
            flows[:, 1:-1] = np.minimum(send[:, :-1], receive[:, 1:])
            flows[:, -1] = send[:, -1]
            b = self.bottleneck_cell
            flows[:, b] = np.minimum(flows[:, b], bottleneck_capacity)
            m = self.merge_cell
            # merge_capacity is the lane-drop throat capacity at b. Applying
            # it a second time at m would prematurely throttle the source and
            # suppress the congestion that should form ahead of the throat.
            supply = receive[:, m].copy()
            if b == m:
                supply = np.minimum(supply, bottleneck_capacity)
            main_send = send[:, m - 1]
            ramp_send = np.minimum(waiting / dh, self.ramp_capacity_vph)
            ramp_merge = np.minimum(ramp_send, np.maximum(p.ramp_priority * supply, supply - main_send))
            flows[:, m] = np.minimum(main_send, supply - ramp_merge)
            vehicles += dh * (flows[:, :-1] - flows[:, 1:])
            vehicles[:, m] += ramp_merge * dh
            upstream -= flows[:, 0] * dh
            waiting -= ramp_merge * dh
            exit_count += flows[:, -1] * dh
            # CFL and supply enforce bounds; only remove floating-point epsilon.
            if np.any(vehicles < -1e-9) or np.any(vehicles > self.lanes * p.jam_density_veh_km * self.dx_km + 1e-9):
                raise RuntimeError("CTM physical bounds violated")
            vehicles = np.maximum(vehicles, 0.0)
            upstream, waiting = np.maximum(upstream, 0.0), np.maximum(waiting, 0.0)
            density_sum += 0.5 * (before + vehicles / self.dx_km)
        state.vehicles[rows], state.upstream_queue[rows] = vehicles, upstream
        state.ramp_queue[rows], state.ramp_transit[rows], state.dropped[rows] = waiting, transit, dropped
        state.cumulative_offered[rows] += (main + ramp) * self.dt / 3600.0
        state.cumulative_outflow[rows] += exit_count
        state.steps[rows] += 1
        rho = density_sum / (self.substeps * self.lanes) @ self._observation
        return rho.astype(np.float32), (exit_count * 3600.0 / self.dt).astype(np.float32)

    def rollout(self, mainline_vph, ramp_inflow_vph):
        """Physical arrays (B, K) -> density (B, K, Nx), exit flow (B, K)."""
        main, ramp = np.asarray(mainline_vph), np.asarray(ramp_inflow_vph)
        if main.ndim != 2 or main.shape != ramp.shape or main.shape[1] != self.K:
            raise ValueError(f"rollout rates must both have shape (B, {self.K})")
        state = self.new_branch_cache(len(main))
        rho = np.empty((len(main), self.K, self.Nx), np.float32)
        flow = np.empty((len(main), self.K), np.float32)
        for k in range(self.K):
            rho[:, k], flow[:, k] = self.advance(state, main[:, k], ramp[:, k])
        return rho, flow

    def _history(self, branch_in, k, member):
        branch = np.asarray(branch_in)
        if branch.ndim != 3 or branch.shape[1:] != (2, self.K):
            raise ValueError(f"branch history must have shape (B, 2, {self.K})")
        k = np.asarray(k, dtype=np.int64)
        member = np.asarray(member, dtype=np.int64)
        if k.shape != (len(branch),) or member.shape != k.shape or np.any(k < 0) or np.any(k >= self.K):
            raise ValueError("invalid per-row query indices")
        if np.any(member != 0):
            raise ValueError("CTMPlant has only member 0")
        return branch, k

    def predict_step_cached(self, branch_in, k, member, cache):
        branch, k = self._history(branch_in, k, member)
        if len(cache.steps) != len(branch):
            raise ValueError("cache row count does not match history")
        # Sequential rows need one interval. Out-of-order queries replay only
        # their own prefix; other environment rows retain independent state.
        reset = np.flatnonzero(cache.steps != k)
        cache.reset_rows(reset)
        rho = np.empty((len(branch), self.Nx), np.float32)
        flow = np.empty(len(branch), np.float32)
        while np.any(cache.steps <= k):
            rows = np.flatnonzero(cache.steps <= k)
            step = cache.steps[rows].copy()
            r, q = self.advance(cache, branch[rows, 0, step] * self.norm.demand_scale,
                                branch[rows, 1, step] * self.norm.inflow_scale, rows)
            done = step == k[rows]
            rho[rows[done]], flow[rows[done]] = r[done], q[done]
        return rho, flow

    def predict_step(self, branch_in, k, member):
        return self.predict_step_cached(branch_in, k, member, self.new_branch_cache(len(branch_in)))

    def predict_all_members_step_cached(self, branch_in, k, cache):
        rho, q = self.predict_step_cached(branch_in, k, np.zeros(len(branch_in), np.int64), cache)
        return rho[None], q[None]

    def predict_all_members_step(self, branch_in, k):
        return self.predict_all_members_step_cached(branch_in, k, self.new_branch_cache(len(branch_in)))

    def predict_full(self, branch_in):
        branch = np.asarray(branch_in)
        self._history(branch, np.zeros(len(branch), np.int64), np.zeros(len(branch), np.int64))
        rho, q = self.rollout(branch[:, 0] * self.norm.demand_scale, branch[:, 1] * self.norm.inflow_scale)
        return rho.transpose(0, 2, 1)[None], q[None]
