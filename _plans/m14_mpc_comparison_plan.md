# Plan: controlled comparison of MPC design choices

Date: 2026-10-08. Status: first development pilot launched; later stages pending.

## Question

Does the reported Surrogate-MPC performance reflect limited numerical optimization,
a short planning horizon, the control parameterization, or the terminal objective?
Distinguish improvement of the surrogate objective from improvement of actual SUMO TTS.

## Existing evidence

Reuse `_progress/m14_mpc_diagnosis.json` and its accompanying progress report as
exploratory evidence. The October 4 pilot used five selected test profiles, the
seed-0 ensemble, and SUMO seed 100. Its rounded mean TTS was 212 veh h for the
original MPC, 79 for CEM with six control blocks and a 30-minute horizon, and 95
for PI-ALINEA. These are not full-benchmark results and do not isolate a solver
effect: the improved configuration also changes horizon and parameterization.

## Staged comparison

1. **Numerical optimization on identical saved states.** Compare the original
   sigmoid/Adam-30 implementation with projected Adam on bounded actions,
   L-BFGS-B with automatic gradients, and CEM. Use identical surrogate, objective,
   horizon, bounds, starting sequences, and control representation for the three
   new solvers. Keep the original implementation as a separate historical
   reference because its parameterization differs. Measure best feasible
   objective versus elapsed time; include Adam budgets of 30, 100, and 300 steps
   as a convergence diagnostic. No additional SUMO evaluations are needed once
   a fixed development-state bank exists. Check objective parity and gradients
   away from nonsmooth points before interpreting solver differences.
2. **Solver and control representation in closed loop.** At a fixed 30-minute
   horizon and the existing terminal coefficient 0.5, compare the three new
   solvers with (a) independent actions every 30 seconds and (b) six constant
   control blocks. This six-configuration comparison separates solver changes
   from restricting the control sequence. Add the original MPC reference.
3. **Horizon.** With the development-selected solver and representation, compare
   10 minutes, 30 minutes, and the entire remaining episode. For blocked controls,
   keep the number of blocks fixed and disclose that block duration then changes.
   This is a practical planning-design comparison, not a pure horizon effect at
   fixed temporal resolution. All configurations still apply only the first
   action before observing the next state and replanning.
4. **Terminal cost.** At the selected finite horizon, compare coefficients 0,
   0.5, and 5 on the existing waiting-vehicle terminal term. Larger coefficients
   are not assumed better: this term penalizes waiting, not mainline congestion.
   Hold coefficient 0.5 fixed in the main horizon comparison; separately report
   a full-remaining-horizon, zero-terminal-cost case to match the finite-episode
   TTS objective. A learned terminal value is a separate future experiment.

Screen configurations on validation profiles with matched SUMO seeds. Start
with one ensemble, then check finalists across ensembles 0, 1, and 2. Freeze
the exact profile list, seeds, hardware, solve-time budgets, and selection rule
in a run manifest before execution. Select by development SUMO TTS subject to
a declared online computation budget; do not select on predicted cost alone.
Estimate total runtime from a short isolated timing pilot before the larger run.

## Fairness, measurements, and final evaluation

- Keep the surrogate checkpoints, state correction, demand forecasts, SUMO
  configuration, TTS definition, and action bounds fixed. Account for each
  solver's starts and all restarts in its online compute cost. Compare equal
  wall-clock budgets on the same hardware, and additionally show convergence
  curves; equal iteration counts are not equal computational budgets.
- Report actual SUMO TTS, mean/max queues, breakdown frequency, action variation,
  mean/p95 solve time, deadline misses, and predicted-versus-realized cost.
  Record solver termination and feasibility. A better surrogate objective
  without better SUMO TTS indicates that solver quality alone is insufficient.
- Preserve per-episode results, traces, configuration/checkpoint hashes, solver
  random seeds, and software versions. Charge development selection episodes
  and their compute to tuning. Report online MPC latency separately.
- Freeze finalists before final evaluation using the paper's three-ensemble,
  90-ID/36-OOD-per-ensemble structure. The old five diagnostic test profiles
  have already informed design: a repeat on the old benchmark is a post-hoc
  comparison. Use additional untouched profiles for a confirmatory claim,
  evaluating the relevant reference controllers on the same new profiles.
- Do not update Table II or claim a general MPC-versus-PPO conclusion from the
  diagnostic pilot alone.

## Implementation needed

The existing diagnostic runner hardcodes `test.json` and a local filesystem
root. Before new runs, add explicit validation/profile-file selection, portable
paths, a common bounded-action interface, L-BFGS-B and projected Adam, persistent
run manifests, and complete timing/termination logging. Reuse the existing
surrogate cost implementation rather than introducing a second objective.

## Authorized initial execution

The user requested launch on 2026-10-08. Implemented the new comparison in
`m14/scripts/mpc_diag/comparison_mpc.py` and `run_comparison.py`, leaving the
historical diagnostic scripts and paper unchanged. Installed SciPy 1.17.1 in
the existing virtual environment. Objective parity, directional derivatives,
and solver smoke checks passed before launch; 11 optimizer tests passed.

Initial pilot: ensemble seed 0, validation indices 17/8/2 with their prescribed
SUMO seeds 10017/10008/10002. These cover maximum, middle, and lower peak demand
and were selected without observing new outcomes. Seven configurations yield
21 full SUMO episodes: historical Adam-30/H20 and projected Adam, L-BFGS-B,
CEM at H60 with free controls or six blocks. New solvers share four starting
candidates and a one-second soft wall budget per decision, with overruns and
30-second control deadline misses recorded. Historical Adam retains its
original iteration budget. Runs are serial on one CPU thread for comparable
timing. This limited pilot is not the full development selection or final test.

Run artifacts: `m14/runs/study/mpc_comparison_20261008/pilot_s0/`.
Frozen-state solver-budget sweeps can reuse the exact pre-decision states
retained in episode traces after this pilot.
