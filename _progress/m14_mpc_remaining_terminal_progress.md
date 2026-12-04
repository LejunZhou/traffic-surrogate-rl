# Progress: full remaining episode with terminal cost

Plan: `_plans/m14_mpc_remaining_terminal_plan.md`.

- Confirmed the prior zero-terminal experiment completed all 18 episodes.
- Archived its exact runner/solver source snapshots after checking hashes.
- Added the `remaining_terminal` suite with coefficient 0.5, leaving all other
  experimental settings matched to `remaining_zero`.
- Added explicit fixed-action checks that terminal-on minus terminal-off cost
  equals 0.5 * dt_hours * (final ramp queue + final upstream backlog) / TTS scale.
- Added a regression test verifying the two suites differ only in terminal
  weight and variant name. Verification is in progress; no new SUMO results yet.

## Verified and launched (2026-10-09 06:48 UTC)

- Objective parity passed at k=0, 20, 118 with effective horizons 120, 100, 2.
  All three checks had zero observed difference from the original objective.
- The fixed-action terminal penalty check passed, including strictly positive
  penalties at all three states. Normalized directional-gradient discrepancies
  were below 0.001. All six real-model solver smoke checks returned feasible
  plans with objectives no worse than their shared starting candidates.
- Regression tests: 12 passed, including the matched-suite check.
- Launched PID 67801, with process-scoped idle-sleep guard PID 67802. The run
  contains 18 development episodes; estimate 35-45 minutes of awake runtime,
  based on the completed zero-terminal run (37.49 minutes).

Artifacts: `m14/runs/study/mpc_remaining_terminal_20261009/pilot_s0/`, including
verification, manifest, status, log, per-episode traces and eventual summaries.
Resume only after the active process has stopped:

```sh
.venv-traffic-rl/bin/python m14/scripts/mpc_diag/run_comparison.py pilot --suite remaining_terminal --out m14/runs/study/mpc_remaining_terminal_20261009/pilot_s0
```

No performance results from this suite are available yet. Compare its paired
profile results against both previous suites after completion.

## Live check (2026-10-09 07:17 UTC)

14/18 episodes complete; PID 67801 is alive. CEM free actions is on its third
profile, step 30/120; three CEM six-block episodes follow. Approximately 8-10
minutes of awake runtime remain. All completed episodes met the 30-second
control deadline.

Completed three-profile TTS means (veh h), full remaining horizon:

| Configuration | Terminal 0 | Terminal 0.5 |
|---|---:|---:|
| Projected Adam free | 156.80 | 141.60 |
| Projected Adam six blocks | 67.62 | 68.03 |
| L-BFGS-B free | 95.66 | 140.12 |
| L-BFGS-B six blocks | 67.09 | 67.53 |

CEM three-profile means are pending. Do not compare its partial averages with
completed configurations. The completed six-block results show no improvement
from adding this terminal penalty in this small fixed-budget pilot. These
single-ensemble development results do not establish statistical superiority;
time-limited solvers can also execute different numbers of iterations per run.
