# Sample-Efficient Surrogate Traffic Model for RL-Based Traffic Flow Control

This repository implements a surrogate-accelerated reinforcement learning pipeline for ramp metering control on a highway segment.

## Pipeline

1. Build a SUMO traffic simulation (1-lane mainline + 100 m acceleration lane + one on-ramp)
2. Generate training data by sweeping over ramp metering signals at a fixed mainline demand
3. Train a DeepONet surrogate to predict density trajectories from control inputs
4. Wrap the surrogate as a Gymnasium environment for fast RL training
5. Train PPO in both the surrogate environment and directly in SUMO
6. Evaluate both policies in SUMO and compare performance

Phase 1 (M1–M7) built these pieces at constant demand. The current phase (M8–M12, next
section) re-uses them for time-varying demand with a plant-model surrogate, an ensemble
environment, a data-aggregation loop and a SUMO-episode ledger.

> **Current experiment setting: [`m14/`](m14/README.md).** The paper study (ACC 2027) now runs from the
> self-contained `m14/` folder: the M14 road with a **60 km/h ramp**, the Q_{k+1} queue reward, direct
> SUMO-PPO at 1000 episodes, Surrogate-MPC, and Tables I/II (`python run.py pipeline`, then
> `python run.py seeds --new-seeds 1 2` for policy seeds 1–2; Colab: `colab/m14_ramp60.ipynb`,
> `colab/m14_seeds.ipynb`; status: `_progress/m14_ramp60_colab_progress.md`). The repository-root
> pipeline below (`src/`, `configs/`, `scripts/run_v3b_study.sh`) is the earlier milestone code: its
> "v3b" study is the original 120 km/h-ramp run. The original three-lane M15 v4 stopped after its
> pilot. A busier-ramp M15 follow-up compared six PPO training plants on new demand profiles.
> [Three-lane results and experiment record](_progress/m15_busy_surrogate_baselines_progress.md)

## Setup

**Option A — self-contained venv (macOS / Linux, no system SUMO needed).** The
[`eclipse-sumo`](https://pypi.org/project/eclipse-sumo/) wheel ships the SUMO
binaries (`sumo`, `netconvert`, `sumo-gui`) plus `traci`/`sumolib`, so the whole
toolchain lives inside the project venv. Python >= 3.11 is required; if the
system Python is older, [`uv`](https://docs.astral.sh/uv/) can fetch one:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh      # one-time, installs to ~/.local/bin
uv python install 3.11
uv venv .venv-traffic-rl --python 3.11
uv pip install --python .venv-traffic-rl/bin/python -e ".[dev,sumo]"   # pins SUMO 1.27.1

source .venv-traffic-rl/bin/activate                  # puts sumo/netconvert on PATH
export PYTHONPATH=src
sumo --version && python -m pytest tests/test_reward.py -q
```

`.venv-traffic-rl/` is gitignored. With the venv activated no `SUMO_HOME` export
is needed (the `sumo` package resolves it to its own `site-packages/sumo`).

**Option B — system SUMO.** Install [SUMO >= 1.18](https://sumo.dlr.de/docs/Downloads.php)
(Windows MSI, macOS framework, or `apt`), make sure `sumo` is on your PATH, then:

```bash
pip install -e ".[dev]"
```

## Surrogate-in-the-loop pipeline (M8–M12, 2026-09-13)

The M8–M12 phase (`draft_pipeline.md`; theory note `theory_analysis.md`; plans `_plans/m8_*` … `m12_*`, progress
`_progress/m8_*` … `m12_*`) turns the DeepONet into a **plant model** driven by the two
physical boundary inflows, trains PPO on a batched ensemble surrogate, and closes a
budgeted data-aggregation loop. Every SUMO rollout is counted in a ledger
(`runs/ledger/<study>.jsonl`, one line per episode with its purpose).

```
                SUMO (1 EE / rollout)                        learning (0 EE)
 profile family ──► scenario v2 ──► rollout store ──► DeepONet ensemble ──► SurrogateVecEnv ──► PPO
 (family_v1.yaml)   (per-block flows,  (npz: ρ, q_out,   (GRU branch, ρ̂ + q̂,   (16 episodes,        │
                    occupancy density)  d, r, q_r, Q)      5 bootstrap members)   analytic queue)      │
                          ▲                 ▲                                                          │
                          └── top-3 checkpoints × 18 V profiles (54 EE / round) ◄──────────────────────┘
```

One-command driver (demo budgets on a CPU laptop, ~4 h; paper budgets via env vars):

```bash
source .venv-traffic-rl/bin/activate; export PYTHONPATH=src
python src/sumo_env/demand_profiles.py                                   # freeze V / T / O (done, committed)
python scripts/run_scenario_characterisation.py --workers 8              # E0 (404 EE, reused as data)
python scripts/generate_round0_dataset.py --target-total 480 --workers 8 # round-0 behaviour mixture
python scripts/train_ensemble.py --config configs/surrogate/plant_v2.yaml --out-dir runs/surrogate/plant_v2_round0
python scripts/eval_surrogate_regimes.py --ensemble runs/surrogate/plant_v2_round0 --split val   # round-0 gate
sh scripts/run_study.sh          # E2 parity, aggregation loop, ALINEA tuning, direct SUMO PPO, A2, MPC,
                                 # single-surrogate / one-step / anticipative arms, final eval on T and O, figures
STUDY=paper STEPS_PER_ROUND=1000000 ROUNDS=4 DIRECT_EE="200 700 2000" SEEDS="0 1 2" sh scripts/run_study.sh
# scenario v3 (M14): 60 km/h ramp, stop line 100 m before the merge, 28-vehicle ramp storage enforced in both envs;
# add `--overlay configs/rl/env_v3.yaml` to any train_ppo call, or use configs/experiments/round0_v3.yaml for the data stages
# scenario v3b (M14, original 120 km/h study; the current 60 km/h rerun lives in m14/): simulated ramp = 200 m acceleration segment at 120 km/h joining at 10 deg, meter at its start (D = 1200 veh/h),
# uncapped virtual queue priced by the TTS reward, merge-station density from the through lane only;
# demand family v2 (configs/profiles/family_v2.yaml, frozen sets configs/profiles/v2/: all peaks/surges over by minute 45, surge <= 800 veh/h);
# overlay configs/rl/env_v3b.yaml, data config configs/experiments/round0_v3b.yaml; layout figure _progress/figures/m14_v3b_road_layout.png
# v3b study: sh scripts/run_v3b_study.sh (SMOKE=1 for a 20-min end-to-end check; SCENARIO_OVERLAY / PROFILE_SETS_DIR select the scenario)
# v3b demo result (2026-09-15, seed 0, 5 rounds, stop rule fired at 5): A1 aggregation -41.0..-41.5 on T from 854 EE on vs tuned PI-ALINEA -46.4 (+5 [3, 7]), direct PPO -50.2 at 855 EE and -74.4 at 290 EE; _progress/m14_scenario_v3_progress.md s14
# scenario v4 (M15, in progress): v3b on a three-lane mainline (LC2013 defaults, lane-averaged station densities, breakdown threshold 30 on the lane mean);
# capacity sweep: mainline alone ~6150 veh/h, merge breaks down at a lane-0 load d/3 + r > ~2450 (same per-lane capacity as v3b) -> lane-aware storage
# rule / feedforward; demand family v3 (configs/profiles/family_v3.yaml, sets configs/profiles/v3/), configs scenario_v4 / round0_v4 / env_v4 / plant_v4;
# E0 on v4 (2026-09-15): metering lever almost absent (lane-0 jam leaves lanes 1-2 free; best schedule beats the best constant by <= 28 veh h on 4/12
# profiles, 0 elsewhere) -> study on hold, scenario variant to be chosen; study command when it resumes:
# MILESTONE=m15 SCENARIO=v4 PROFILE_SETS_DIR=configs/profiles/v3 sh scripts/run_v3b_study.sh; _progress/m15_scenario_v4_three_lane_progress.md
sh scripts/run_m13.sh            # M13: how small can round 0 be? 240-rollout stores (original vs closed-loop-heavy
                                 # mixture, no run-7 policy) + aggregation until the stop rule; figures in _progress/figures/m13
```

Individual stages: `python -m rl.train_ppo --config configs/rl/ppo_common.yaml --overlay configs/rl/env_surrogate.yaml`
(or `env_sumo.yaml`, `env_sumo_finetune.yaml --init-policy <zip>`), `scripts/run_aggregation_loop.py`,
`scripts/eval_policy_profiles_sumo.py --policies <zip|u=0.3|alinea:...|mpc:<ensemble_dir>> --set test`,
`scripts/reward_parity_check.py`, `scripts/run_e1_surrogate_study.py`, `scripts/plot_sample_efficiency.py`.

Key decisions made while building it (details and numbers in the progress files):

- **Time-varying demand** on 5-min blocks from a seeded family (`configs/profiles/family_v1.yaml`);
  frozen validation (18), test (30 × 3 seeds) and OOD (12 × 3) sets in `configs/profiles/`.
- **Scenario v2** (`configs/sumo/scenario_v2.yaml`): the M7 geometry with `speed_dev` 0.03 and a
  bounded occupancy density estimator (ρ = occ·1000/5 m per lane, clipped at 143 veh/km/lane,
  lane-averaged) used by both the surrogate target and the RL observation.
- **Reward form.** E0 showed that the M7 three-term reward cannot see the delay a merge breakdown
  causes (no dynamic schedule beat a constant under it although TTS drops by 20–65 veh h), so the
  primary training reward is total time spent per step, r_k = −(N_k + Q_k + P_k)·Δt/3600
  (vehicles on the mainline + ramp queue + conservation-estimated backlog; `reward.form: tts`),
  identical in both environments. The three-term form is the "old reward" ablation.
- **Plant model.** Branch input (2, K) = [d/2500, q_r/1600]; a 2-layer GRU read-out (the dilated
  causal conv of the draft is 20× slower on CPU and kept as the ablation); trunk 3 × 512 split into
  density and flow halves; band-weighted MSE + exit-flow MSE; 5 bootstrap members.
- **SurrogateVecEnv** never sees the action: u → released inflow through the analytic queue → branch history.

## Repository structure

```
configs/          YAML config files for SUMO, surrogate, RL, and experiments
data/             Raw simulation outputs, processed datasets, and train/val/test splits
src/
  sumo_env/       SUMO network construction, simulation runner, detectors, dataset generation
  surrogate/      DeepONet model, dataset loader, loss, training loop, evaluation
  rl/             Gymnasium environments (surrogate + SUMO), reward, PPO training, evaluation
  utils/          Config loading, logging, plotting
scripts/          Shell scripts to run each pipeline stage end-to-end
notebooks/        Exploratory notebooks
```

## Running the pipeline

```bash
# 1. Generate dataset
bash scripts/make_dataset.sh configs/experiments/phase1.yaml

# 2. Train surrogate
bash scripts/train_surrogate.sh configs/surrogate/baseline.yaml

# 3. Evaluate surrogate model
PYTHONPATH=src python -m surrogate.eval --help

# 4. Train PPO in surrogate environment
bash scripts/train_ppo_surrogate.sh configs/rl/ppo_surrogate.yaml

# 5. Evaluate in SUMO
bash scripts/eval_in_sumo.sh configs/rl/ppo_surrogate.yaml runs/rl/<run_name>/final_model.zip
```

### Quick start: run a single simulation

```bash
# macOS only: set SUMO environment (framework install).
# Windows: SUMO_HOME and PATH are set by the Eclipse SUMO MSI installer
# system-wide; no exports needed.
export SUMO_HOME="/Library/Frameworks/EclipseSUMO.framework/Versions/Current/EclipseSUMO"
export PYTHONPATH="$SUMO_HOME/share/sumo/tools:$PYTHONPATH"
export PATH="$SUMO_HOME/bin:$PATH"

# Run one rollout with the current Phase 1 config (1-lane mainline + accel lane)
python scripts/run_rollout.py \
  --config configs/sumo/phase1_1.yaml \
  --ramp-rate 0.5 \
  --output-index test
```

## Fixed one-hour demand dataset (restored local generator)

The canonical loading → overload → recovery schedule is defined once in
[`m14/configs/scenario.yaml`](m14/configs/scenario.yaml), under `demand.profile_segments`.
Both this generator and the full M14 study use it.
The generator samples each linear segment at the start of each 30-second interval,
then holds that rate constant for the interval. All samples use the exact demand
schedule; four ramp-control families rotate across samples. Dataset size and
outputs remain in `configs/experiments/dataset_time_varying.yaml`.

From the project root with the SUMO environment activated:

```bash
bash scripts/make_dataset.sh configs/experiments/dataset_time_varying.yaml
# One episode, without trying to create train/validation/test splits:
PYTHONPATH=src python -m sumo_env.dataset_generation --config configs/experiments/dataset_time_varying.yaml --n-samples 1 --no-splits
# Continue after existing sample indices:
PYTHONPATH=src python -m sumo_env.dataset_generation --config configs/experiments/dataset_time_varying.yaml --append --n-samples 100
```

Defaults: 1,000 episodes, a discarded 180-second pre-roll at the initial demands
and meter setting 0.5, then 120 saved control intervals. Vehicles already on the road
carry over from the pre-roll. The upstream ramp queue and fractional meter
accumulators reset to zero, and pending ramp insertions are cancelled before
recording. `recording_initial_ramp_queue` records this zero initial condition;
`ramp_queue[k]` remains the end-of-interval queue and can be nonzero in interval 0. Outputs go to `data/raw/time_varying/` and 80/10/10
splits to `data/splits/time_varying/`. Saved arrays include both demand channels,
commanded control, confirmed ramp inflow, queue, density, and flow; scalar demand
fields are episode means. The config uses `m14/configs/scenario.yaml`: a 60 km/h ramp, 120 km/h
mainline, 10° merge, 1,200 veh/h meter capacity, and occupancy-based density
with only the through lane measured at the merge. The same fixed schedule
is used throughout M14; its native environments use the scenario warmup and reset the ramp queue before recording.

## Phase 1 scope (as built)

- 1-lane mainline + 100 m acceleration lane downstream of the on-ramp, 2000 m total, one on-ramp at 1300 m
- DeepONet trained on density trajectories only (speed/flow logged for diagnostics)
- PPO observation: density at 19 detectors + current demand + normalized time index + analytical queue (22 features)
- Reward (Milestone 7, SUMO path): `-delta · max(0, q_ref - q_out)/q_ref - beta · (queue / queue_norm)^2 - gamma · std(rho)/sigma_ref` — lost mainline outflow + ramp queue + spatial uniformity (see "Reward setup" below). The surrogate path runs the same reward with `delta = 0` (no flow prediction).
- Mainline demand: single constant 2000 vph, ramp demand cap 800 vph
- Multi-demand family training (low / medium / high constant + mild peak profile) is a deferred follow-up (Milestone 2c)

## Reward setup

Both PPO paths optimize a reward computed each control step by `src/rl/reward.py::reward_terms` and called identically from `SurrogateEnv` and `SumoEnv`. The reward is a sum of three non-positive, O(1)-per-step penalty terms:

```
r(t) = -delta * max(0, q_ref - q_out(t)) / q_ref     # lost mainline outflow (network arrivals)
       -beta  * (queue(t) / queue_norm)^2              # quadratic in on-ramp queue
       -gamma * std(rho(t)) / sigma_ref                # spatial uniformity of density
```

with `rho` the 19-detector density vector (veh/km), `queue` the virtual ramp queue (vehicles) and `q_out` the outflow downstream of the merge (veh/h): in `SumoEnv` the exact count of vehicles leaving the network per control interval. (The det_18 loop flow is also logged as `det18_flow_vph`, but E1 `getLastStepVehicleNumber` double-counts vehicles that straddle a 1 s step boundary — ~1.2× at 100 km/h — so it is not used for the reward.) The episode return is the undiscounted sum over the 120 control steps (PPO itself discounts with `gamma_ppo = 0.99`).

**Weights** — `RewardWeights` in `src/rl/reward.py`, overridden per experiment via the `env.reward` block of the PPO config:

| Symbol       | `ppo_sumo.yaml` | `ppo_surrogate.yaml` | What it controls |
| ------------ | --------------- | -------------------- | ---------------- |
| `delta`      | 4.0             | **0.0**              | Weight on lost outflow. Must be 0 on the surrogate path: the DeepONet predicts density only, so no outflow is available there. |
| `beta`       | 1.0             | 1.0                  | Quadratic ramp-queue penalty. |
| `gamma`      | 1.3             | 1.0                  | Density-std (hotspot) penalty. |
| `q_ref`      | 2260 veh/h      | —                    | Outflow reference. Measured peak from the M6 constant-policy table; the IDM 1-lane capacity (~2970 veh/h) is the alternative. |
| `queue_norm` | 400 veh         | 200 veh              | Queue normaliser. |
| `sigma_ref`  | 6.0 veh/km      | 67.7167              | Std normaliser (~dataset density std on the SUMO path; the surrogate value is the legacy divisor from the "Working PPO Surrogate" run). |
| `warmup_s`   | 90 s            | 0                    | Reward masked to 0 before this time (first vehicle reaches det_18 after ~60 s). |

**Balancing the three terms.** The SUMO weights are chosen so that no single term decides the optimum: `scripts/run_u_sweep_sumo.py` rolls constant policies u = 0.0 … 1.0 through SUMO and `scripts/balance_reward_terms.py` proposes `delta/beta/gamma` that equalise each term's episode-sum range across the sweep (anchored at `beta = 1`). The values above are a first pass from the M6 logged stats; re-run the sweep before training on a new scenario.

**Virtual queue model** (same formula in both envs — `src/rl/sumo_env_wrapper.py` and `src/rl/surrogate_env.py`):

```
queue[k+1] = max(0, queue[k] + arrivals - min(queue[k] + arrivals, u_k * discharge))
arrivals = discharge = ramp_demand_vph * dt_ctrl_s / 3600 = 6.67 veh / step
```

At `ramp_demand_vph = 800` and `dt_ctrl_s = 30 s`, the queue grows by `(1 - u_k) * 6.67` vehicles per step (~800 over a closed-ramp episode, 0 over an open-ramp episode) and never drains faster than arrivals. **Important for SumoEnv:** this virtual queue is what feeds the reward; SUMO's *measured* ramp occupancy (`traci.edge.getLastStepVehicleNumber("ramp")`) is recorded in the `info` dict for diagnostics only.

### Generating training data on the current SUMO scenario (read before regenerating M2)

Each newly generated rollout `.npz` (from dataset generation or `scripts/run_rollout.py`)
stores `exit_boundary_flow_vph = flow[-3:, :].mean(axis=0)`: the arithmetic mean
of the last three detector flows at each control timestep, in veh/h. With the
current scenario, these detectors are at 1700, 1800, and 1900 m, and the field
is a float32 array of shape `(120,)` for the 120 thirty-second intervals.
This uses the existing detector measurements and their measurement caveats;
the RL reward's separate network-exit count is unchanged. Existing `.npz`
files can derive the same series from `flow`, but are not updated automatically.

Ramp measurements in newly generated files use SUMO-confirmed road entries
(`getDepartedIDList`), recorded in the control interval when each entry occurs:

- `ramp_departed_count`: integer number of confirmed ramp entries per interval.
- `ramp_inflow_vph`: `ramp_departed_count * 3600 / dt_ctrl_s`.
- `ramp_queue`: upstream arrivals minus confirmed entries, sampled at interval
  end in `metered_queue` mode; zero in `open_loop` mode.
- `ramp_pending_count`: accepted ramp requests still waiting for SUMO insertion
  at interval end. These are already included in `ramp_queue` in metered mode.
- `ramp_flow_measurement`: the scalar string `"confirmed_departures"`, identifying
  the corrected measurement convention.

Both `.npz` writers save these fields. Successful `vehicle.add()` calls reserve
demand but do not reduce the queue or increase measured inflow. Discarded requests
retain their metered demand for retry. `ramp_control` uses confirmed inflow divided
by `ramp_ref_vph` in metered mode; `ramp_control_cmd` preserves the requested action.
SUMO can insert pending requests after the action changes, so measured inflow can
differ from the current requested release rate. This represents a virtual meter
at entry to SUMO; the ramp road geometry and RL environment are unchanged.
Older files without `ramp_flow_measurement` do not establish confirmed entry
timing. They need regeneration to obtain these measurements; aggregate request
counts alone cannot reconstruct delayed entries.

The scenario every M7 result uses is `configs/sumo/phase1_1.yaml` on **SUMO 1.27.1**
(`pip install -e ".[dev,sumo]"` pins it; other SUMO versions insert traffic differently,
see `_progress/milestone_7_progress.md` §7.1). Dataset generation
(`scripts/make_dataset.sh configs/experiments/dataset_constant_inflow.yaml`) picks the
scenario up automatically — routes are written with `departSpeed="desired"`, SUMO runs with
`--extrapolate-departpos`, and blocked vehicles wait — verified end-to-end on 2026-08-29.
Three things differ from the M2 dataset generated on the old Windows SUMO:

1. **The regime is different.** The old SUMO delivered only ≈ 1470 vph of the scheduled
   2000 vph mainline, so M2 was free flow throughout (density mean 18.7 veh/km). SUMO 1.27.1
   delivers the full 2000 vph, and the merge breaks down once ramp flow exceeds ≈ 480–560 vph
   at that demand (§7.9). The generator draws `ramp_control` uniformly in [0, 1] as a fraction
   of `ramp_demand_vph` = 800, so with `demand_levels: [2000]` **most samples gridlock for the
   rest of the hour** (smoke test: density mean 128 veh/km). If you want a mix of regimes,
   spread `dataset.demand_levels` over 1500–2000 (1500 + 800 never breaks down; 2000 + 800 does
   above u ≈ 0.6); if you want free flow only, cap the control range or use ≤ 1600 vph.
2. **Ramp semantics (metered queue, same as the RL env).** With `demand.ramp_model:
   metered_queue` (the `phase1_1.yaml` default since 2026-08-29) the generator runs the same
   virtual queue as `SumoEnv`: vehicles arrive at `ramp_demand_vph`, wait upstream of the
   meter, and the control signal u releases `min(u · ramp_discharge_vph, queue)` per step — so
   the ramp inflow exceeds the arrival rate exactly when a queue exists and u > 0.5 (up to
   1600 vph; smoke test: 1560 vph at u ≈ 1 after a low-u period). Each npz stores
   `ramp_control` = **physical inflow / 1600** (the DeepONet branch input), `ramp_control_cmd`
   = the command u, `ramp_inflow_vph`, and `ramp_queue`. A surrogate trained on such data must
   be driven with `env.surrogate_branch_input: inflow_frac` in `SurrogateEnv` (the released
   flow, not the raw action); the M2/M3 open-loop dataset and its checkpoint keep `"action"`.
   `ramp_model: open_loop` restores the M2 behaviour (inflow = u · ramp_demand_vph, no queue).
3. **Known measurement caveats, unchanged:** detector flow (and hence density = flow/speed)
   from E1 `getLastStepVehicleNumber` over-counts by ≈ 1.2× in free flow, and in gridlock
   the occupancy fallback saturates (summed lanes on the acceleration segment → up to
   400 veh/km). Both are listed under "Open items" in the M7 progress file.

For a demand-range dataset use `configs/experiments/dataset_demand_range.yaml` (mainline 1500–2000 × ramp 400/600/800; `dataset.ramp_demand_levels` is cycled per sample together with `demand_levels`, and each sample's `ramp_demand_vph` is stored in its npz). `vehicle.speed_dev` is 0 (fully deterministic; the SUMO seed then changes nothing) — set it
to e.g. 0.03 via the dataset config's SUMO overrides if seed-to-seed variability is wanted.

**Why this form — M5 → M5b → M5c → M7 history:**

- **M5** used `-mean(density)` only. PPO converged to action mean ≈ 0.84 — essentially the ramp-open corner.
- **M5b** added a linear `-beta * queue` term and swept β. No β broke the u = 1.0 corner: at u ≡ 1.0 the queue is identically 0, so a linear queue term is free there.
- **M5c** replaced the density term with a ReLU `-alpha * max(0, mean(rho) - 20)` and made the queue quadratic. PPO found an interior policy (action mean 0.688) on the surrogate; transferred to SUMO it beat direct SUMO training (M6/M6b), which collapsed to u ≡ 0.
- **M7 (current)** replaces the ReLU-on-mean-density proxy with a direct **outflow** term. The proxy's threshold (20 veh/km) was tuned to fire at u ≈ 1, but in this scenario u = 1 is also the *maximum-outflow* state (2260 vph vs 1867 at u = 0.5): the term penalised throughput rather than protecting it. The outflow term rewards served flow directly; `std` keeps the hotspot penalty; the quadratic queue is unchanged. Caveat: at 2000 + 800 vph (< ~2970 vph capacity) SUMO shows no capacity drop, so outflow is monotone in u and the interior optimum still comes from the std/queue trade — see `_plans/milestone_7_plan.md`.

Details: `_plans/milestone_7_plan.md`, `_progress/milestone_7_progress.md`, and `_progress/milestone_5b_progress.md` / `_progress/milestone_5c_progress.md` for the earlier iterations.

## Milestones completed

- **M1** — Built the SUMO simulation pipeline (programmatic network construction, 19 detectors at `[100, 200, …, 1900]` m, single-rollout TraCI runner) on the 1-lane mainline + 100 m acceleration lane geometry pinned in `configs/sumo/phase1_1.yaml`.
- **M2** — Generated 120 SUMO rollouts at fixed 1500 vph mainline demand by sweeping ramp metering signals across 4 control families (constant, piecewise constant, smooth, ramp-step); 0 teleports, train/val/test split 84/18/18 in `data/raw/training_data/`.
- **M3** — Trained a DeepONet surrogate (`u(t) → density(x, t)`) for 1000 epochs on the M2 dataset; achieved **test rel-L2 = 0.074**, well under the 0.15 acceptance gate.
- **M4** — Implemented `SurrogateEnv`, a Gymnasium environment that runs the M3 checkpoint with the same observation / action / shared-reward contract as `SumoEnv` so PPO training code is environment-agnostic; 7 pytest smoke tests pass.
- **M5 / M5b / M5c** — Trained PPO on the surrogate (~3 min per 100k timesteps); iterated through three reward forms — baseline `-mean(density)` collapsed to u≈0.84, M5b's linear queue penalty sweep showed no β can break the u=1.0 corner trap, and **M5c's nonlinear `-α·ReLU(mean(ρ)−ρ_freeflow) − β·(queue/queue_norm)² − γ·std(ρ)`** finally produced a genuinely interior metering policy (action mean 0.688, std 0.426).
- **M6** — Trained PPO directly in SUMO at 20k timesteps (~35 min, M5c reward); the SUMO-trained policy collapsed to u≈0 (sample starvation — only 42 PPO iterations vs M5c's 209) while the M5c surrogate-trained policy transferred to SUMO with only a 13% reward drop and **beat the SUMO-trained policy in SUMO by ~48%** — the headline surrogate-acceleration result. M6b at 100k SUMO timesteps (~3 hours, currently running) is testing whether the corner collapse goes away with more sample budget.
- **M7** — Replaced the density-ReLU reward term with a direct mainline-**outflow** term, balanced the three terms from a constant-u sweep (`scripts/run_u_sweep_sumo.py` + `scripts/balance_reward_terms.py`), and fixed two SUMO+PPO blockers: a zero-initialised Gaussian on a [0, 1] action box (→ `env.symmetric_action`) and drifting exploration beside the merge's capacity cliff (→ `log_std_init −2` + `EvalCallback` best-checkpoint saving). Result on SUMO 1.27.1 at 2000 + 800 vph: `best_model.zip` return −61 (u ≈ 0.52, 2367 vph served, no breakdown) vs −65 for constant u = 0.5; the nominal best constant u = 0.6 (−43) is a knife edge that ±0.03 action noise tips into gridlock. The scenario itself is fully deterministic (SUMO seed has no effect); with a mild 3 % driver-speed spread (`vehicle.speed_dev`, new knob) the capacity edge drops to u ≈ 0.5, constant u = 0.5 is robust (−66 ± 0.1 over 10 seeds) and the deterministic-trained policy gridlocks in 9/10 seeds — so the next step is training under heterogeneity (`scripts/run_seed_sweep_sumo.py`). A SUMO scenario bug found on the way: after any merge breakdown, SUMO's `departSpeed="max"` left the mainline entry in a self-sustaining slow-insertion state (~76 km/h, ~1550 vph) for the rest of the episode, so every post-jam episode silently ran at reduced demand. Fixed in `configs/sumo/phase1_1.yaml` (`vehicle.depart_speed: desired` + `--extrapolate-departpos`; blocked vehicles wait and are conserved — the backlog drains after the jam at ≈2090 vph and is logged as `pending_mainline`, or set `max_depart_delay_s` to discard and count them instead; the ramp virtual queue is decremented on actual departure) — post-jam insertion is back to 2000 vph and a cleared jam no longer poisons the rest of the episode, verified with `scripts/run_forced_jam_sumo.py`; `scripts/check_demand_range_sumo.py` confirms exact insertion and jam recovery at every mainline demand 1500–2000 vph, with the merge capacity depending on the ramp share (2000 + 480 ok, 1600 + 800 breaks down). **Run 5 (demand-range PPO, 2026-08-29):** trained on mainline 1500–2000 × ramp 400–800 vph with `speed_dev 0.03`; `best_model.zip` (24k steps) learned a demand-conditioned throttle (u 0.36 → 0.23 from 1500 to 2000 vph), grid mean −70 over 18 cells × 3 seeds vs −86 for the best constant, 3/54 breakdowns (`scripts/eval_policy_grid_sumo.py`); the run later degraded from a PPO trust-region blow-up (`approx_kl` 0.11, no `target_kl`). **Run 6** (same setup + `target_kl 0.02`, lr 1e-4, 80k steps) fixed the collapse (best deterministic eval −56 at 57.6k, no late degradation) and is 10–30 return units better in every cell below 1900 vph, but its best checkpoint acts ~0.03 higher at 2000 vph and gridlocks 2000 + 800 in all 3 seeds (grid mean −70.5, 9/54 breakdowns vs run 5's −70.1, 3/54) — single-seed checkpoint selection rewards luck on knife-edge cells. **Run 7** (same training, `--seed 1`, checkpoint every eval pass + post-hoc multi-seed selection, `scripts/select_checkpoint_multiseed.py`) fixed that and produced the current reference policy `best_model_multiseed.zip` (ckpt 72k): grid mean **−60.7**, worst episode −103, 0 catastrophic episodes over 18 cells × 3 seeds — dominating every constant and both earlier runs on mean, tail and worst case. It is real feedback control (u 0.44 → 0.20 with mainline demand, re-opens with queue pressure, and cuts u to recover from transient jams — 11/11 flagged episodes end in free flow; analysis figures in `_progress/figures/`). The ramp meter can now actually drain its queue: `ramp_discharge_vph: 1600` decouples the meter's saturation flow from the 800 vph arrival rate (u is the green fraction of 1600 vph, so u = 0.5 passes the full demand and u = 1 flushes a backlog at +800 vph; earlier constant-u results re-index as u_new = u_old/2, byte-identically), `env.ramp_demand_levels` samples the ramp arrival rate per episode, and `training.action_init_u` starts PPO at a chosen metering rate instead of SB3's accidental u = 0.5. SUMO tests before training (`_progress/milestone_7_progress.md` §7.10): at 2000 vph mainline the merge margin (~480 vph) is below the 800 vph arrivals, so the queue can only be drained when arrivals drop (400 vph → drained) or mainline demand is lower (1500 → an 800 vph release clears a 65-vehicle queue in 10 min). Ahead of a demand-range run the ramp arrival rate was added to the observation (`env.observe_ramp_demand`, 22 → 23 features) and the reward re-balanced over a 3 × 3 demand grid (99 constant-u episodes; δ 3.57 / β 1 / γ 0.063, `scripts/balance_reward_terms.py` is grid-aware). Deterministic no-jam episodes are unchanged in substance (returns move by ≤ 2), but the fixed scenario is harsher under driver heterogeneity — the old `"max"` insertion had been smoothing platoons — so at `speed_dev 0.03` the robust constant is now u = 0.45 (−81, 0/10 breakdowns; u = 0.5 breaks down in 3/10 seeds). Details: `_progress/milestone_7_progress.md`.
- **Classical baselines (ALINEA / PI-ALINEA, 2026-08-31)** — Added the standard local ramp-metering feedback controllers as tuned baselines (`src/rl/baseline_controllers.py`; spec strings like `alinea:ki=15,rho=37,det=12` work anywhere a policy path does, e.g. `scripts/eval_policy_grid_sumo.py`). ALINEA is an integral regulator on the density at a merge-area detector with anti-windup and an optional queue-override lower bound; PI-ALINEA adds a proportional (damping) term. Tuning over detector × set-point × gain (288 episodes) found: the detector must sit at the **merge nose (1300 m)** — detectors ≥ 1400 m are downstream of the bottleneck, stay free-flowing during a jam, and drive the controller into gridlock at u ≈ 1; low gain (K_I 15) and a set-point ~25 % above the free-flow merge density (37 veh/km) win; the PI term is a tie (no distant downstream bottleneck in this geometry). Final benchmark, 18 cells × 3 seeds: run 7 @ 72k **−60.7** (published seeds 0/1/2) / **−61.3** (held-out 100/101/102) vs ALINEA −62.7 / −63.5, PI-ALINEA −62.8 / −62.8, u = 0.25 −85.6 / −84.6 — all feedback policies share the same worst case (the 1500+400 pass-through floor) with 0 catastrophic episodes. The learned policy's ~2-point margin comes from pre-emptive metering on the high-ramp cells (−13…−20 at 1500–1700 + 800 vph, 11 vs ~27 transient jams) using its queue/demand observations; ALINEA wins the 1900/2000 + 400 cells. Details: `_progress/alinea_baseline_progress.md`.

The scenario specifies a 180-second simulation warmup at the initial demand
and meter setting `u=0.5`, followed by the full 3600-second recorded schedule.
At recording start, the upstream ramp queue, pending ramp insertions, and meter
accumulators are cleared; admitted vehicles remain on the road. Warmup samples
are excluded from recorded trajectories and metrics. The existing 90-second
reward mask remains separate. Rollouts save initial density and vehicle inventory.
Surrogate resets use the training-set mean initial state, saved in checkpoints;
data and checkpoints from a different warmup protocol must be regenerated.
