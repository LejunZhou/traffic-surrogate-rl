"""M14 Gymnasium environment backed by live SUMO through TraCI.

At each 30-second decision, the controller meters the virtual ramp queue;
confirmed departures reduce that queue. Interval detector aggregates become
the next observation. M14 uses offered demand profiles, occupancy density at
19 stations, through-lane density at the merge, and a TTS reward. The current
observation contains normalized densities, mainline/ramp demands, time and
queue, with optional configured demand look-ahead.

The environment and network helpers retain configurable geometry and density
estimators for tests. configs/scenario.yaml defines the M14 v3b experiment.
"""

from __future__ import annotations

import copy
import warnings
import os
from pathlib import Path

import numpy as np
import gymnasium as gym
from gymnasium import spaces

try:
    import traci
except ImportError as exc:
    raise ImportError(
        "TraCI not found. Install SUMO >= 1.18 and ensure the SUMO Python "
        "bindings are on PYTHONPATH, for example: "
        "export PYTHONPATH=$SUMO_HOME/share/sumo/tools:$PYTHONPATH"
    ) from exc

from rl.reward import RewardWeights, backlog_estimate, offered_q_ref, reward_terms as compute_reward_terms
from sumo_env.demand_profiles import DemandProfile, resolve_profile_source
from sumo_env.detectors import build_detector_file, get_detector_ids_per_lane, get_x_grid
from sumo_env.network_builder import build_network, _write_routes
from sumo_env.ramp_queue import queue_override_rate
from utils.config import load_config, merge_configs


def density_from_loops(
    sum_count: np.ndarray, sum_speed: np.ndarray, speed_count: np.ndarray,
    sum_occ_per_lane: list[np.ndarray], n_substeps: int, step_len: float,
    method: str, vehicle_length_m: float, effective_length_m: float, jam_density: float,
    merge_station_lanes: str = "mean", num_mainline_lanes: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate one control interval of E1 readings into (density, speed, flow).

    sum_count / sum_speed / speed_count are summed over lanes and sub-steps;
    sum_occ_per_lane[j] holds the per-lane occupancy sums (%) at position j.
    With "mainline", exclude the extra acceleration lane at the merge.
    Live simulations supply the road lane count. For standalone readings
    covering the corridor, ordinary stations identify the through-lane count.
    """
    if merge_station_lanes not in ("mean", "mainline"):
        raise ValueError(f"unknown merge_station_lanes {merge_station_lanes!r} (expected 'mean' or 'mainline')")
    flow_vph = sum_count / (n_substeps * step_len) * 3600.0
    mean_speed_mps = np.where(speed_count > 0, sum_speed / np.maximum(speed_count, 1), 0.0)
    mean_speed_kmph = mean_speed_mps * 3.6
    if num_mainline_lanes is None:
        num_mainline_lanes = min((len(station) for station in sum_occ_per_lane), default=1)
    if method == "occupancy":
        dens = np.zeros(len(sum_occ_per_lane), dtype=np.float64)
        for j, occ_lanes in enumerate(sum_occ_per_lane):
            occ_frac = np.asarray(occ_lanes, dtype=np.float64) / (n_substeps * 100.0)
            per_lane = np.minimum(occ_frac * (1000.0 / effective_length_m), jam_density)
            if merge_station_lanes == "mainline" and per_lane.size == num_mainline_lanes + 1:
                per_lane = per_lane[1:]          # lane 0 is the ramp / acceleration lane
            dens[j] = float(np.mean(per_lane))
        density = dens
    elif method == "qv":
        sum_occ = np.asarray([float(np.sum(o)) for o in sum_occ_per_lane], dtype=np.float64)
        mean_occ_frac = sum_occ / (n_substeps * 100.0)
        density_occ = mean_occ_frac * (1000.0 / vehicle_length_m)
        density = np.where(mean_speed_kmph > 5.0, flow_vph / np.maximum(mean_speed_kmph, 1e-6), density_occ) / num_mainline_lanes
    else:
        raise ValueError(f"unknown density_method {method!r} (expected 'qv' or 'occupancy')")
    return density.astype(np.float32), mean_speed_kmph.astype(np.float32), flow_vph.astype(np.float32)


class SumoEnv(gym.Env):
    """Gymnasium environment wrapping SUMO via TraCI."""

    metadata: dict = {"render_modes": []}

    # Each SumoEnv owns a labelled TraCI connection so that several envs can
    # be alive in one process (e.g. the PPO training env plus an EvalCallback
    # env). Every TraCI-touching method switches to its own label first.
    _instance_counter: int = 0

    num_mainline_lanes = 1
    count_system_tts = False

    def __init__(self, config: dict) -> None:
        """
        Args:
            config: SUMO RL environment config. Usually this is the ``env``
                    section from configs/ppo.yaml.
        """
        super().__init__()
        self.env_config = copy.deepcopy(config)
        self.project_root = Path(
            self.env_config.get("project_root", Path(__file__).resolve().parents[2])
        ).resolve()
        self.sumo_config = self._load_sumo_config(self.env_config)

        sim_cfg = self.sumo_config["simulation"]
        det_cfg = self.sumo_config["detectors"]
        demand_cfg = self.sumo_config["demand"]

        self.num_mainline_lanes = int(self.sumo_config["network"].get("num_lanes", 1))
        self.count_system_tts = bool(self.env_config.get("count_system_tts", False))
        self.step_len = float(sim_cfg["step_length_s"])
        self.dt_ctrl = int(sim_cfg["dt_ctrl_s"])
        self.dt_ctrl_steps = int(round(self.dt_ctrl / self.step_len))
        if not np.isclose(self.dt_ctrl_steps * self.step_len, self.dt_ctrl):
            raise ValueError("dt_ctrl_s must be an integer multiple of step_length_s")

        self.duration_s = float(sim_cfg["duration_s"])
        self.T_ctrl = int(self.duration_s / self.dt_ctrl)
        self.warmup_s = float(sim_cfg.get("ramp_warmup_s", 0.0))
        self.simulation_warmup_s = float(sim_cfg.get("warmup_s", 0.0))
        self.warmup_ramp_control = float(sim_cfg.get("warmup_ramp_control", 0.5))
        if (not np.isfinite(self.simulation_warmup_s) or self.simulation_warmup_s < 0
                or not np.isclose(self.simulation_warmup_s / self.dt_ctrl, round(self.simulation_warmup_s / self.dt_ctrl))):
            raise ValueError("simulation.warmup_s must be a nonnegative multiple of dt_ctrl_s")
        if not 0 <= self.warmup_ramp_control <= 1:
            raise ValueError("simulation.warmup_ramp_control must be in [0, 1]")
        self.base_seed = int(sim_cfg.get("seed", self.env_config.get("seed", 42)))
        self.sumo_binary = str(self.env_config.get("sumo_binary", sim_cfg["sumo_binary"]))
        # SUMO --max-depart-delay (seconds). Vehicles that cannot be inserted
        # within this delay are *discarded* instead of staying pending and
        # being replayed later at SUMO's slower re-insertion rate (~1550 vph
        # with departSpeed="max"), which quietly turned every post-jam
        # episode into a lower-demand scenario (progress M7 §7.6). -1 keeps
        # SUMO's default (wait forever). Discards are counted in info.
        self.max_depart_delay_s = float(sim_cfg.get("max_depart_delay_s", -1.0))
        # Extra SUMO command-line options (list of strings), e.g.
        # ["--extrapolate-departpos"] so vehicles whose depart time falls
        # between 1 s steps are placed as if inserted on time.
        self.sumo_extra_args = [str(a) for a in (sim_cfg.get("sumo_extra_args") or [])]
        if 0.0 <= self.max_depart_delay_s < self.step_len:
            warnings.warn(
                "simulation.max_depart_delay_s < step_length_s: vehicles discarded "
                "within their first step are never observed as pending, so "
                "discarded_mainline will under-count.",
                stacklevel=2,
            )
        self.ramp_demand_vph = float(demand_cfg["ramp_demand_vph"])
        # Meter saturation flow: the action u is the green fraction of this
        # discharge capacity, release = u * ramp_discharge_vph (capped by the
        # queue). Must exceed the arrival rate for a queue to be drainable;
        # default (= arrival rate) reproduces the M5–M7 behaviour where the
        # queue could never shrink. Same lookup order as SurrogateEnv.
        _queue_cfg = self.env_config.get("queue", {}) or {}
        self.ramp_discharge_vph = float(
            self.env_config.get(
                "ramp_discharge_vph",
                _queue_cfg.get(
                    "discharge_vph",
                    demand_cfg.get("ramp_discharge_vph", self.ramp_demand_vph),
                ),
            )
        )
        if not np.isfinite(self.ramp_discharge_vph) or self.ramp_discharge_vph <= 0.0:
            raise ValueError(f"ramp_discharge_vph must be positive, got {self.ramp_discharge_vph}")
        # M14 (scenario v3): finite ramp storage and the meter stop line.
        # ramp_queue_max_veh: cap on the virtual queue; when it would bind, the
        # meter is forced open (u = max(u_policy, u_min)) — identical rule in
        # SurrogateVecEnv. None / 0 = unlimited (v2 behaviour).
        # ramp_stopline_offset_m: released vehicles are inserted this far
        # upstream of the merge nose (0 = at the ramp start, v2 behaviour).
        _qmax = self.env_config.get("ramp_queue_max_veh", demand_cfg.get("ramp_queue_max_veh"))
        self.ramp_queue_max_veh = float(_qmax) if _qmax else None
        self.ramp_stopline_offset_m = float(
            self.env_config.get("ramp_stopline_offset_m", demand_cfg.get("ramp_stopline_offset_m", 0.0)) or 0.0
        )
        self._ramp_depart_pos: str | None = None
        self._queue_override_steps = 0
        self._queue_cap_exceeded_steps = 0
        # Per-episode ramp arrival rate, sampled like demand_levels at reset()
        # (or forced via reset(options={"ramp_demand_vph": ...})).
        self.ramp_demand_levels = [
            float(v) for v in self.env_config.get("ramp_demand_levels", [self.ramp_demand_vph])
        ]
        if not self.ramp_demand_levels or any(v < 0.0 for v in self.ramp_demand_levels):
            raise ValueError("env.ramp_demand_levels must be a non-empty list of rates >= 0")
        self.current_ramp_demand_vph = float(self.ramp_demand_levels[0])
        self.min_ramp_demand = float(min(self.ramp_demand_levels))
        self.max_ramp_demand = float(max(self.ramp_demand_levels))
        self.vehicle_length_m = float(det_cfg["vehicle_length_m"])
        # Density estimator (see module docstring).
        self.density_method = str(det_cfg.get("density_method", "qv")).lower()
        self.min_gap_m = float(self.sumo_config.get("vehicle", {}).get("min_gap_m", 2.0))
        self.merge_station_lanes = str(det_cfg.get("merge_station_lanes", "mean")).lower()
        if self.merge_station_lanes not in ("mean", "mainline"):
            raise ValueError("detectors.merge_station_lanes must be 'mean' or 'mainline'")
        self.occupancy_effective_length_m = float(
            det_cfg.get("occupancy_effective_length_m", self.vehicle_length_m)
        )
        self.jam_density_veh_km = float(
            det_cfg.get("jam_density_veh_km", 1000.0 / (self.vehicle_length_m + self.min_gap_m))
        )
        # Breakdown threshold of the episode metrics (max station density, >= 5 min;
        # sumo_env.rollout.breakdown_flags). 60 veh/km/lane on the single-lane
        # scenarios; a lane-averaged multi-lane density needs a lower value (M15).
        self.breakdown_density_veh_km = float(det_cfg.get("breakdown_density_veh_km", 60.0))

        self.demand_levels = [
            float(v)
            for v in self.env_config.get(
                "demand_levels", [demand_cfg["mainline_demand_vph"]]
            )
        ]
        if not self.demand_levels:
            raise ValueError("env.demand_levels must contain at least one demand level")
        self.min_demand = float(min(self.demand_levels))
        self.max_demand = float(max(self.demand_levels))

        # ---- profile mode (M8) ------------------------------------------
        self.profile_family, self.profile_set = resolve_profile_source(
            self.env_config.get("profiles"), self.project_root, dt_ctrl_s=self.dt_ctrl
        )
        self.profile_mode = self.profile_family is not None or self.profile_set is not None
        self._profile_cursor = 0
        self.current_profile: DemandProfile | None = None
        obs_cfg = dict(self.env_config.get("observation", {}) or {})
        self.lookahead_steps = int(obs_cfg.get("lookahead_steps", 0))
        if self.lookahead_steps < 0:
            raise ValueError("observation.lookahead_steps must be >= 0")
        self.demand_norm_vph = float(obs_cfg.get("demand_norm", 2500.0))
        self.ramp_norm_vph = float(obs_cfg.get("ramp_norm", 1000.0))
        default_norm = "fixed" if self.profile_mode else "minmax"
        self.obs_normaliser = str(obs_cfg.get("normaliser", default_norm))
        if self.obs_normaliser not in ("fixed", "minmax"):
            raise ValueError("observation.normaliser must be 'fixed' or 'minmax'")
        clip = obs_cfg.get("clip", [-3.0, 25.0] if self.profile_mode else None)
        self.obs_clip = None if clip is None else (float(clip[0]), float(clip[1]))
        # Append the (normalised) ramp arrival rate to the observation.
        # Off by default in grid mode so pre-§7.10 policies keep their 22-dim
        # input; always on in profile mode.
        self.observe_ramp_demand = bool(
            self.env_config.get("observe_ramp_demand", self.profile_mode)
        )

        self.density_mean = float(self.env_config.get("density_mean", 0.0))
        self.density_std = max(float(self.env_config.get("density_std", 1.0)), 1e-6)
        reward_cfg = self.env_config.get("reward", {}) or {}
        self.reward_weights = RewardWeights.from_config({**reward_cfg, "num_lanes": self.num_mainline_lanes})
        queue_cfg = self.env_config.get("queue", {}) or {}
        self.queue_scale = float(
            self.env_config.get(
                "queue_scale",
                self.env_config.get(
                    "queue_norm_scale",
                    obs_cfg.get(
                        "queue_norm",
                        queue_cfg.get(
                            "scale",
                            reward_cfg.get(
                                "queue_scale",
                                reward_cfg.get(
                                    "queue_norm",
                                    max(
                                        self.ramp_demand_vph
                                        * self.duration_s
                                        / 3600.0,
                                        1.0,
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            )
        )
        if not np.isfinite(self.queue_scale):
            raise ValueError("queue_scale must be finite.")
        if self.queue_scale <= 0.0:
            raise ValueError("queue_scale must be positive.")

        self.reward_warmup_s = float(
            self.env_config.get(
                "reward_warmup_s",
                reward_cfg.get("warmup_s", 0.0),
            )
        )
        if not np.isfinite(self.reward_warmup_s):
            raise ValueError("reward_warmup_s must be finite.")
        if self.reward_warmup_s < 0.0:
            raise ValueError("reward_warmup_s must be non-negative.")

        self.det_ids_per_lane = get_detector_ids_per_lane(self.sumo_config)
        self.x_grid = get_x_grid(self.sumo_config)
        self.N_x = len(self.det_ids_per_lane)
        self.dx_km = float(self.x_grid[1] - self.x_grid[0]) / 1000.0 if self.N_x > 1 else 0.1
        self._cum_offered = 0.0
        self._cum_served = 0.0
        self.t_grid = np.arange(self.T_ctrl, dtype=np.float32) * self.dt_ctrl

        self.network_dir = self._resolve_path(
            self.env_config.get(
                "network_dir",
                self.sumo_config.get("output", {}).get("network_dir", "data/networks/rl"),
            )
        )
        self.network_dir.mkdir(parents=True, exist_ok=True)
        SumoEnv._instance_counter += 1
        self._traci_label = f"sumo_env_{SumoEnv._instance_counter}_{os.getpid()}"
        reuse = bool(self.env_config.get("reuse_network", False))
        net_path = self.network_dir / "net.net.xml"
        if reuse and net_path.exists():
            self.network_files = {"net": str(net_path.resolve()),
                                  "route": str((self.network_dir / "routes.rou.xml").resolve())}
        else:
            self.network_files = build_network(str(self.network_dir), self.sumo_config)
        self.detector_file = str((self.network_dir / "detectors.add.xml").resolve())
        if not (reuse and Path(self.detector_file).exists()):
            build_detector_file(self.detector_file, self.sumo_config)
        self.routes_by_demand: dict[float, str] = {}
        if not self.profile_mode:
            for demand_vph in self.demand_levels:
                self._route_for_demand(demand_vph)

        self.action_space = spaces.Box(
            low=np.array([0.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.obs_dim = self.N_x + 3 + int(self.observe_ramp_demand) + 2 * self.lookahead_steps
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.obs_dim,),
            dtype=np.float32,
        )

        self.rng = np.random.default_rng(self.base_seed)
        self.episode_index = 0
        self.k = 0
        self.current_demand_vph = float(self.demand_levels[0])
        self.mainline_profile = np.full(self.T_ctrl, self.current_demand_vph, dtype=np.float32)
        self.ramp_profile = np.full(self.T_ctrl, self.current_ramp_demand_vph, dtype=np.float32)
        self.current_density = np.zeros(self.N_x, dtype=np.float32)
        self.current_sumo_seed = self.base_seed
        self._started = False
        self._veh_counter = 0
        self._ramp_arrival_accumulator = 0.0
        self._ramp_release_accumulator = 0.0
        self._virtual_queue_length = 0.0
        self._insert_attempts = 0
        self._insert_success = 0
        self._insert_rejected = 0
        self._teleports = 0
        self._arrived_vehicles = 0
        self._queue_samples: list[float] = []
        self._physical_ramp_samples: list[int] = []
        self._reset_insertion_bookkeeping()

    # ------------------------------------------------------------------ API
    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        """Start a new SUMO simulation with a sampled demand profile.

        options (all optional):
            demand_vph, ramp_demand_vph   grid mode: force the constant cell
            sumo_seed                     SUMO random seed
            profile                       DemandProfile or its dict (profile mode)
            profile_index                 index into the frozen set (profile mode)

        Returns:
            observation: shape (obs_dim,)
            info: dict
        """
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.close()
        options = options or {}
        profile = self._choose_profile(options)
        if profile is not None:
            self.current_profile = profile
            self.mainline_profile = profile.mainline_vph[: self.T_ctrl].astype(np.float32)
            self.ramp_profile = profile.ramp_vph[: self.T_ctrl].astype(np.float32)
            if len(self.mainline_profile) != self.T_ctrl:
                raise ValueError(f"profile has {len(self.mainline_profile)} steps, env expects {self.T_ctrl}")
            self.current_demand_vph = float(self.mainline_profile[0])
            self.current_ramp_demand_vph = float(self.ramp_profile[0])
            route_file = self._route_for_profile(profile)
        else:
            self.current_profile = None
            if "demand_vph" in options:
                demand_vph = float(options["demand_vph"])
            else:
                demand_vph = float(self.rng.choice(self.demand_levels))
            self.current_demand_vph = demand_vph
            if "ramp_demand_vph" in options:
                ramp_demand_vph = float(options["ramp_demand_vph"])
            else:
                ramp_demand_vph = float(self.rng.choice(self.ramp_demand_levels))
            self.current_ramp_demand_vph = ramp_demand_vph
            self.mainline_profile = np.full(self.T_ctrl, demand_vph, dtype=np.float32)
            self.ramp_profile = np.full(self.T_ctrl, ramp_demand_vph, dtype=np.float32)
            route_file = self._route_for_demand(demand_vph)

        if "sumo_seed" in options:
            sim_seed = int(options["sumo_seed"])
        elif seed is not None:
            sim_seed = int(seed)
        else:
            sim_seed = self.base_seed + self.episode_index
        self.current_sumo_seed = sim_seed
        sumo_cmd = [
            self.sumo_binary,
            "--net-file",
            self.network_files["net"],
            "--route-files",
            route_file,
            "--additional-files",
            self.detector_file,
            "--step-length",
            str(self.step_len),
            "--seed",
            str(sim_seed),
            "--no-step-log",
            "--no-warnings",
            "--collision.action",
            "warn",
        ]
        if self.max_depart_delay_s >= 0.0:
            sumo_cmd += ["--max-depart-delay", str(self.max_depart_delay_s)]
        sumo_cmd += self.sumo_extra_args

        traci.start(sumo_cmd, label=self._traci_label)
        self._started = True
        self.episode_index += 1
        self.k = 0
        self.current_density = np.zeros(self.N_x, dtype=np.float32)
        self._veh_counter = 0
        self._ramp_arrival_accumulator = 0.0
        self._ramp_release_accumulator = 0.0
        self._virtual_queue_length = 0.0
        self._insert_attempts = 0
        self._insert_success = 0
        self._insert_rejected = 0
        self._teleports = 0
        self._queue_override_steps = 0
        self._queue_cap_exceeded_steps = 0
        self._arrived_vehicles = 0
        self._system_vehicle_seconds = 0.0
        self._queue_samples = []
        self._physical_ramp_samples = []
        self._cum_offered = 0.0
        self._cum_served = 0.0
        self._reset_insertion_bookkeeping()

        self.warmup_info = {}
        for _ in range(int(round(self.simulation_warmup_s / self.dt_ctrl))):
            self.current_density, _, _, _ = self._advance_control_interval(
                self.warmup_ramp_control, float(self.ramp_profile[0]))
        self.warmup_info = {
            "queue_before_reset": float(self._virtual_queue_length),
            "pending_ramp_before_reset": len(self._ramp_pending_ids),
            "teleports": self._teleports,
        }
        for veh_id in sorted(self._ramp_pending_ids):
            traci.vehicle.remove(veh_id)
        # Keep admitted traffic, density, and the vehicle ID counter. Reset
        # upstream queue, meter phases, and all recorded-horizon diagnostics.
        self._virtual_queue_length = 0.0
        self._ramp_arrival_accumulator = self._ramp_release_accumulator = 0.0
        self._insert_attempts = self._insert_success = self._insert_rejected = 0
        self._teleports = self._arrived_vehicles = 0
        self._system_vehicle_seconds = 0.0
        self._queue_samples = []; self._physical_ramp_samples = []
        self._reset_insertion_bookkeeping()
        self._prev_pending = set(traci.simulation.getPendingVehicles())
        pending_main = sum(not v.startswith("ramp_") for v in self._prev_pending)
        self.initial_density = self.current_density.copy()
        self.initial_inventory = float(traci.vehicle.getIDCount() + pending_main)
        # Include traffic already present in conservation accounting, but not
        # in recorded-horizon demand, throughput, or travel-time counters.
        self._cum_offered = self.initial_inventory
        self._cum_served = 0.0
        obs = self._make_observation()
        info = {
            "simulation_warmup_s": self.simulation_warmup_s,
            "recording_initial_ramp_queue": 0.0,
            "initial_inventory": self.initial_inventory,
            "cum_offered_veh": self._cum_offered,
            "cum_served_veh": 0.0,
            "demand_vph": self.current_demand_vph,
            "ramp_demand_vph": self.current_ramp_demand_vph,
            "mainline_demand_vph": float(self.mainline_profile[0]),
            "ramp_arrival_vph": float(self.ramp_profile[0]),
            "ramp_discharge_vph": self.ramp_discharge_vph,
            "sumo_seed": sim_seed,
            "time_s": 0.0,
            "profile_set": self.current_profile.set_name if self.current_profile else "grid",
            "profile_index": int(self.current_profile.index) if self.current_profile else -1,
            "backend": "sumo",
        }
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Apply ramp metering, advance SUMO, read detectors, compute reward.

        Args:
            action: shape (1,), ramp metering rate ∈ [0, 1]

        Returns:
            observation: shape (obs_dim,)
            reward: float
            terminated: bool
            truncated: bool
            info: dict
        """
        if not self._started:
            raise RuntimeError("Call reset() before step().")

        ramp_rate = float(np.clip(np.asarray(action, dtype=np.float32).reshape(-1)[0], 0.0, 1.0))
        u_requested = ramp_rate
        query_k = min(self.k, self.T_ctrl - 1)
        d_k = float(self.mainline_profile[query_k])
        r_k = float(self.ramp_profile[query_k])
        self.current_demand_vph = d_k
        self.current_ramp_demand_vph = r_k
        queue_before = float(self._virtual_queue_length)
        # finite ramp storage (M14): force the meter open when the cap would bind
        u_min = queue_override_rate(queue_before, r_k, self.ramp_queue_max_veh, self.ramp_discharge_vph, self.dt_ctrl)
        ramp_rate = max(ramp_rate, u_min)
        queue_override = ramp_rate > u_requested + 1e-9
        self._queue_override_steps += int(queue_override)
        density, speed, flow, interval_info = self._advance_control_interval(ramp_rate, r_k)
        self.current_density = density
        # Mainline outflow = vehicles that left the network during this
        # control interval (traci.simulation.getArrivedNumber, summed over
        # the 30 sub-steps). This is an exact count. The E1 loop flow at
        # det_18 (flow[-1]) over-counts by ~(1 + L / (v * dt)) because a
        # vehicle straddling a 1 s step boundary is counted twice (~1.2x at
        # 100 km/h, worse when slow); it is kept in info for diagnostics.
        outflow_vph = float(interval_info.get("interval_arrived", 0)) * 3600.0 / self.dt_ctrl
        det18_flow_vph = float(flow[-1])
        q_ref_k = offered_q_ref(
            self.reward_weights, d_k, r_k, queue_before, self.ramp_discharge_vph, self.dt_ctrl
        )
        terminal_step = (self.k + 1) >= self.T_ctrl
        dt_h = self.dt_ctrl / 3600.0
        self._cum_offered += (d_k + r_k) * dt_h
        self._cum_served += outflow_vph * dt_h
        on_road = float(np.sum(density)) * self.dx_km * self.num_mainline_lanes
        queue_end = float(self._virtual_queue_length)
        # reward charges the end-of-interval queue Q_{k+1}, as SurrogateVecEnv does
        # (the interval average stays in info as interval_queue_mean)
        queue_length = queue_end
        queue_cap_exceeded = bool(self.ramp_queue_max_veh is not None and queue_end > self.ramp_queue_max_veh + 0.5)
        self._queue_cap_exceeded_steps += int(queue_cap_exceeded)
        backlog = backlog_estimate(self._cum_offered, self._cum_served, on_road, queue_end)
        reward_terms = self._reward_terms(
            density, queue_length, outflow_vph, q_ref=q_ref_k, terminal=terminal_step, backlog_veh=backlog
        )
        raw_reward = float(reward_terms["reward"])
        reward_warmup_active = self._reward_warmup_active()
        reward = 0.0 if reward_warmup_active else raw_reward

        self.k += 1
        terminated = self.k >= self.T_ctrl
        truncated = False
        obs = self._make_observation()

        info = {
            "time_s": float(min(self.k, self.T_ctrl) * self.dt_ctrl),
            "k": int(self.k),
            "ramp_rate": ramp_rate,
            "u": ramp_rate,
            "u_requested": u_requested,
            "u_override": float(queue_override),
            "queue_max_veh": self.ramp_queue_max_veh if self.ramp_queue_max_veh is not None else -1.0,
            "queue_cap_exceeded": float(queue_cap_exceeded),
            "queue_override_steps": self._queue_override_steps,
            "queue_cap_exceeded_steps": self._queue_cap_exceeded_steps,
            "density": density.copy(),
            "speed": speed.copy(),
            "flow": flow.copy(),
            "mean_density": reward_terms["mean_density"],
            "std_density": reward_terms["std_density"],
            "outflow_vph": reward_terms["outflow_vph"],
            "q_ref": reward_terms["q_ref"],
            "det18_flow_vph": det18_flow_vph,
            "lost_outflow_frac": reward_terms["lost_outflow_frac"],
            "outflow_penalty": reward_terms["outflow_penalty"],
            "mean_speed": float(np.mean(speed)),
            "mean_flow": float(np.mean(flow)),
            "queue_length": queue_length,
            "analytical_queue": queue_length,
            "queue_penalty": reward_terms["queue_penalty"],
            "queue_scale": float(self.queue_scale),
            "queue_norm": self._normalize_queue(queue_length),
            "std_penalty": reward_terms["std_penalty"],
            "terminal_penalty": reward_terms["terminal_penalty"],
            "on_road_veh": reward_terms["on_road_veh"],
            "backlog_veh": reward_terms["backlog_veh"],
            "tts_step_veh_h": reward_terms["tts_step_veh_h"],
            "tts_penalty": reward_terms["tts_penalty"],
            "cum_offered_veh": float(self._cum_offered),
            "cum_served_veh": float(self._cum_served),
            "reward_form": self.reward_weights.form,
            "reward_delta": float(self.reward_weights.delta),
            "reward_beta": float(self.reward_weights.beta),
            "reward_gamma": float(self.reward_weights.gamma),
            "reward_q_ref": float(self.reward_weights.q_ref),
            "reward_sigma_ref": float(self.reward_weights.sigma_ref),
            "reward_queue_norm": float(self.reward_weights.queue_norm),
            "raw_reward": float(raw_reward),
            "reward_warmup_active": float(reward_warmup_active),
            "reward_warmup_s": float(self.reward_warmup_s),
            "demand_vph": self.current_demand_vph,
            "ramp_demand_vph": self.current_ramp_demand_vph,
            "mainline_demand_vph": d_k,
            "ramp_arrival_vph": r_k,
            "ramp_discharge_vph": self.ramp_discharge_vph,
            "arrived_vehicles": self._arrived_vehicles,
            "throughput_vph": self._throughput_vph(),
            "insert_attempts": self._insert_attempts,
            "insert_success": self._insert_success,
            "insert_rejected": self._insert_rejected,
            "teleports": self._teleports,
            "backend": "sumo",
            **interval_info,
        }
        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        """Close the TraCI connection and terminate SUMO."""
        if not self._started:
            return
        try:
            traci.switch(self._traci_label)
            traci.close(False)
        except Exception:
            pass
        finally:
            self._started = False

    # ----------------------------------------------------------- internals
    def _choose_profile(self, options: dict) -> DemandProfile | None:
        """Profile for this episode, or None in grid mode."""
        if "profile" in options and options["profile"] is not None:
            p = options["profile"]
            return p if isinstance(p, DemandProfile) else DemandProfile.from_dict(p)
        if not self.profile_mode:
            return None
        if "profile_index" in options and options["profile_index"] is not None:
            if self.profile_set is None:
                raise ValueError("profile_index requires env.profiles to name a frozen set")
            return self.profile_set[int(options["profile_index"]) % len(self.profile_set)]
        if self.profile_family is not None:
            return self.profile_family.sample(self.rng, "train", self.episode_index)
        p = self.profile_set[self._profile_cursor % len(self.profile_set)]
        self._profile_cursor += 1
        return p

    def _reset_insertion_bookkeeping(self) -> None:
        # Ramp vehicles handed to traci.vehicle.add() that SUMO has not yet
        # placed on the road. add() does not fail when the ramp edge is full;
        # the vehicle becomes *pending*, so the virtual queue is decremented
        # only when SUMO reports the vehicle as departed.
        self._ramp_pending_ids: set[str] = set()
        self._ramp_departed = 0
        # IDs SUMO reported pending after the previous simulation step; a
        # vehicle that leaves this set without departing was discarded by
        # --max-depart-delay.
        self._prev_pending: set[str] = set()
        self._discarded_mainline = 0
        self._discarded_ramp = 0
        self._pending_mainline_max = 0
        self._pending_ramp_max = 0

    def _advance_control_interval(
        self, ramp_rate: float, ramp_arrival_vph: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        traci.switch(self._traci_label)
        sum_count = np.zeros(self.N_x, dtype=np.float64)
        sum_speed = np.zeros(self.N_x, dtype=np.float64)
        speed_count = np.zeros(self.N_x, dtype=np.int32)
        sum_occ_lanes = [np.zeros(len(lane_ids), dtype=np.float64) for lane_ids in self.det_ids_per_lane]
        interval_queue: list[float] = []
        interval_physical_ramp: list[int] = []
        interval_teleports = 0
        interval_insert_attempts = 0
        interval_insert_success = 0
        interval_insert_rejected = 0
        interval_arrived = 0
        interval_ramp_arrivals = 0
        interval_release_capacity = 0
        interval_ramp_departed = 0
        interval_pending_mainline_max = 0
        interval_pending_ramp_max = 0
        n_pending_main = 0
        n_pending_ramp = 0
        arrival_rate = float(ramp_arrival_vph) / 3600.0

        for _ in range(self.dt_ctrl_steps):
            if traci.simulation.getTime() >= self.warmup_s:
                self._ramp_arrival_accumulator += arrival_rate * self.step_len
                n_arrivals = int(self._ramp_arrival_accumulator)
                self._ramp_arrival_accumulator -= n_arrivals
                self._virtual_queue_length += n_arrivals
                interval_ramp_arrivals += n_arrivals

                release_rate = ramp_rate * self.ramp_discharge_vph / 3600.0
                self._ramp_release_accumulator += release_rate * self.step_len
                n_release_capacity = int(self._ramp_release_accumulator)
                self._ramp_release_accumulator -= n_release_capacity
                interval_release_capacity += n_release_capacity

                # Vehicles already handed to SUMO but still pending insertion
                # are still counted in the virtual queue; do not release them
                # a second time.
                releasable = int(self._virtual_queue_length) - len(self._ramp_pending_ids)
                n_release = min(n_release_capacity, max(releasable, 0))
                if self._ramp_depart_pos is None:
                    # stop line `ramp_stopline_offset_m` upstream of the merge nose (M14); "free" = v2
                    if self.ramp_stopline_offset_m > 0.0:
                        ramp_len = float(traci.lane.getLength("ramp_0"))
                        self._ramp_depart_pos = f"{max(ramp_len - self.ramp_stopline_offset_m, 0.0):.2f}"
                    else:
                        self._ramp_depart_pos = "free"
                for _ in range(n_release):
                    self._insert_attempts += 1
                    interval_insert_attempts += 1
                    veh_id = f"ramp_{self._veh_counter}"
                    try:
                        traci.vehicle.add(
                            vehID=veh_id,
                            routeID="route_ramp",
                            typeID="passenger",
                            depart=str(traci.simulation.getTime()),
                            departLane="first",
                            departPos=self._ramp_depart_pos,
                            departSpeed="0",
                        )
                        self._veh_counter += 1
                        self._insert_success += 1
                        interval_insert_success += 1
                        self._ramp_pending_ids.add(veh_id)
                    except traci.exceptions.TraCIException:
                        self._insert_rejected += 1
                        interval_insert_rejected += 1

            traci.simulationStep()

            teleports = int(traci.simulation.getStartingTeleportNumber())
            arrived = int(traci.simulation.getArrivedNumber())
            self._teleports += teleports
            self._arrived_vehicles += arrived
            interval_teleports += teleports
            interval_arrived += arrived

            # Insertion bookkeeping (progress M7 §7.6). Ramp vehicles leave
            # the virtual queue when SUMO actually inserts them; anything that
            # was pending and is now neither pending nor departed was
            # discarded by --max-depart-delay. Discarded ramp vehicles never
            # left the virtual queue, so the queue stays conserved.
            departed_ids = set(traci.simulation.getDepartedIDList())
            pending_ids = set(traci.simulation.getPendingVehicles())
            ramp_gone = self._ramp_pending_ids - pending_ids
            ramp_departed = ramp_gone & departed_ids
            n_ramp_departed = len(ramp_departed)
            self._ramp_pending_ids -= ramp_gone
            self._ramp_departed += n_ramp_departed
            interval_ramp_departed += n_ramp_departed
            self._discarded_ramp += len(ramp_gone) - n_ramp_departed
            self._virtual_queue_length = max(
                self._virtual_queue_length - n_ramp_departed, 0.0
            )
            self._discarded_mainline += sum(
                1
                for v in self._prev_pending - pending_ids - departed_ids
                if not v.startswith("ramp_")
            )
            self._prev_pending = pending_ids
            n_pending_ramp = len(self._ramp_pending_ids)
            n_pending_main = len(pending_ids) - sum(
                1 for v in pending_ids if v.startswith("ramp_")
            )
            self._pending_mainline_max = max(self._pending_mainline_max, n_pending_main)
            self._pending_ramp_max = max(self._pending_ramp_max, n_pending_ramp)
            interval_pending_mainline_max = max(interval_pending_mainline_max, n_pending_main)
            interval_pending_ramp_max = max(interval_pending_ramp_max, n_pending_ramp)

            # Queue sample taken after the step so that a vehicle released and
            # inserted in the same step is counted out of the queue, exactly as
            # before the departure-based accounting.
            if self.count_system_tts:
                self._system_vehicle_seconds += self.step_len * (traci.vehicle.getIDCount() + self._virtual_queue_length + n_pending_main)
            self._queue_samples.append(float(self._virtual_queue_length))
            interval_queue.append(float(self._virtual_queue_length))

            physical_ramp_occupancy = int(traci.edge.getLastStepVehicleNumber("ramp"))
            self._physical_ramp_samples.append(physical_ramp_occupancy)
            interval_physical_ramp.append(physical_ramp_occupancy)

            for j, lane_ids in enumerate(self.det_ids_per_lane):
                for lane_idx, det_id in enumerate(lane_ids):
                    count = traci.inductionloop.getLastStepVehicleNumber(det_id)
                    spd_raw = traci.inductionloop.getLastStepMeanSpeed(det_id)
                    occ = traci.inductionloop.getLastStepOccupancy(det_id)

                    sum_count[j] += count
                    sum_occ_lanes[j][lane_idx] += occ
                    if spd_raw >= 0.0:
                        sum_speed[j] += spd_raw * count
                        speed_count[j] += count

        density, speed, flow = density_from_loops(
            sum_count, sum_speed, speed_count, sum_occ_lanes,
            self.dt_ctrl_steps, self.step_len, self.density_method,
            self.vehicle_length_m, self.occupancy_effective_length_m, self.jam_density_veh_km,
            merge_station_lanes=self.merge_station_lanes,
            num_mainline_lanes=self.num_mainline_lanes,
        )
        # diagnostic (M15 merge-observation test): per-lane occupancy density of the last interval
        self.last_per_lane_density = [
            np.minimum(np.asarray(o, dtype=np.float64) / (self.dt_ctrl_steps * 100.0) * (1000.0 / self.occupancy_effective_length_m),
                       self.jam_density_veh_km) for o in sum_occ_lanes]
        info = {
            "interval_arrived": interval_arrived,
            "interval_teleports": interval_teleports,
            "interval_insert_attempts": interval_insert_attempts,
            "interval_insert_success": interval_insert_success,
            "interval_insert_rejected": interval_insert_rejected,
            "ramp_arrivals": interval_ramp_arrivals,
            "ramp_released": interval_ramp_departed,
            "ramp_inflow_vph": float(interval_ramp_departed) * 3600.0 / self.dt_ctrl,
            "ramp_add_calls": interval_insert_success,
            "ramp_release_capacity": interval_release_capacity,
            "ramp_departed_total": self._ramp_departed,
            "pending_mainline": n_pending_main,
            "pending_ramp": n_pending_ramp,
            "interval_pending_mainline_max": interval_pending_mainline_max,
            "interval_pending_ramp_max": interval_pending_ramp_max,
            "episode_pending_mainline_max": self._pending_mainline_max,
            "episode_pending_ramp_max": self._pending_ramp_max,
            "discarded_mainline": self._discarded_mainline,
            "discarded_ramp": self._discarded_ramp,
            "max_depart_delay_s": self.max_depart_delay_s,
            "queue_after": float(self._virtual_queue_length),
            "interval_queue_mean": float(np.mean(interval_queue)) if interval_queue else 0.0,
            "interval_queue_max": float(max(interval_queue)) if interval_queue else 0.0,
            **({"system_tts_veh_h": self._system_vehicle_seconds / 3600.0} if self.count_system_tts else {}),
            "episode_queue_mean": float(np.mean(self._queue_samples)) if self._queue_samples else 0.0,
            "episode_queue_max": float(max(self._queue_samples)) if self._queue_samples else 0.0,
            "interval_physical_ramp_mean": float(np.mean(interval_physical_ramp)) if interval_physical_ramp else 0.0,
            "interval_physical_ramp_max": int(max(interval_physical_ramp)) if interval_physical_ramp else 0,
            "episode_physical_ramp_mean": float(np.mean(self._physical_ramp_samples)) if self._physical_ramp_samples else 0.0,
            "episode_physical_ramp_max": int(max(self._physical_ramp_samples)) if self._physical_ramp_samples else 0,
        }
        return density, speed, flow, info

    # ---------------------------------------------------------- observation
    def demand_features(self) -> list[float]:
        """[d_k/norm, r_k/norm, (look-ahead ...)] for the *next* interval index."""
        k = min(self.k, self.T_ctrl - 1)
        d_k = float(self.mainline_profile[k])
        r_k = float(self.ramp_profile[k])
        if self.obs_normaliser == "minmax":
            feats = [self._normalize_demand(d_k)]
            if self.observe_ramp_demand:
                feats.append(self._normalize_ramp_demand(r_k))
        else:
            feats = [d_k / self.demand_norm_vph]
            if self.observe_ramp_demand:
                feats.append(r_k / self.ramp_norm_vph)
        if self.lookahead_steps > 0:
            idx = np.clip(np.arange(k + 1, k + 1 + self.lookahead_steps), 0, self.T_ctrl - 1)
            feats.extend((self.mainline_profile[idx] / self.demand_norm_vph).tolist())
            feats.extend((self.ramp_profile[idx] / self.ramp_norm_vph).tolist())
        return feats

    def _make_observation(self) -> np.ndarray:
        return build_observation(
            self.current_density, self.density_mean, self.density_std, self.obs_clip,
            self.demand_features(), float(min(self.k, self.T_ctrl) / max(self.T_ctrl, 1)),
            self._normalize_queue(self._virtual_queue_length),
        )

    def _normalize_ramp_demand(self, ramp_demand_vph: float) -> float:
        span = self.max_ramp_demand - self.min_ramp_demand
        if span <= 0.0:
            return 0.0
        return float((ramp_demand_vph - self.min_ramp_demand) / span)

    def _normalize_demand(self, demand_vph: float) -> float:
        span = self.max_demand - self.min_demand
        if span <= 1e-6:
            return 0.0
        return float((demand_vph - self.min_demand) / span)

    def _normalize_queue(self, queue_length: float) -> float:
        return float(max(queue_length, 0.0) / self.queue_scale)

    def _reward_terms(
        self, density: np.ndarray, queue_length: float, outflow_vph: float | None,
        q_ref: float | None = None, terminal: bool = False, backlog_veh: float = 0.0,
    ) -> dict[str, float]:
        return compute_reward_terms(
            density, queue_length, outflow_vph, self.reward_weights, q_ref=q_ref, terminal=terminal,
            backlog_veh=backlog_veh, dt_ctrl_s=float(self.dt_ctrl),
        )

    def _throughput_vph(self) -> float:
        elapsed_s = max(float(self.k * self.dt_ctrl), self.dt_ctrl)
        return float(self._arrived_vehicles / elapsed_s * 3600.0)

    def _reward_warmup_active(self) -> bool:
        return float(self.k * self.dt_ctrl) < self.reward_warmup_s

    def _route_for_demand(self, demand_vph: float) -> str:
        key = float(demand_vph)
        if key in self.routes_by_demand:
            return self.routes_by_demand[key]

        cfg_for_demand = merge_configs(
            self.sumo_config,
            {"demand": {"mainline_demand_vph": key}},
        )
        route_path = self.network_dir / f"routes_{int(round(key))}.rou.xml"
        _write_routes(route_path, cfg_for_demand)
        self.routes_by_demand[key] = str(route_path.resolve())
        return self.routes_by_demand[key]

    def _route_for_profile(self, profile: DemandProfile) -> str:
        """Per-episode route file (one <flow> per 5-min block), private to this env."""
        route_path = self.network_dir / f"routes_{self._traci_label}.rou.xml"
        _write_routes(route_path, self.sumo_config, profile.mainline_flow_blocks())
        return str(route_path.resolve())

    def _load_sumo_config(self, env_config: dict) -> dict:
        if "sumo" in env_config:
            sumo_config = copy.deepcopy(env_config["sumo"])
        elif "sumo_config" in env_config:
            sumo_config = load_config(str(self._resolve_path(env_config["sumo_config"])))
        elif all(k in env_config for k in ("network", "simulation", "demand", "detectors")):
            sumo_config = copy.deepcopy(env_config)
        else:
            raise KeyError(
                "SUMO env config must provide 'sumo_config', a nested 'sumo' dict, "
                "or direct SUMO config keys."
            )

        overrides = env_config.get("sumo_overrides", {})
        if overrides:
            sumo_config = merge_configs(sumo_config, overrides)
        return sumo_config

    def _resolve_path(self, path: str | Path) -> Path:
        p = Path(path)
        if p.is_absolute():
            return p
        return self.project_root / p


def build_observation(
    density: np.ndarray, density_mean: float, density_std: float, clip: tuple[float, float] | None,
    demand_features: list[float], time_norm: float, queue_norm: float,
) -> np.ndarray:
    """Observation layout shared by SumoEnv and SurrogateVecEnv:
    [z-scored density (clipped) | demand features | k / K | Q / queue_scale]."""
    density_norm = (np.asarray(density, dtype=np.float32) - density_mean) / max(density_std, 1e-6)
    if clip is not None:
        density_norm = np.clip(density_norm, clip[0], clip[1])
    scalars = list(demand_features) + [float(time_norm), float(queue_norm)]
    return np.concatenate([density_norm.astype(np.float32), np.array(scalars, dtype=np.float32)])
