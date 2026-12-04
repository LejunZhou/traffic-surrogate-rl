# Progress: full remaining episode with zero terminal cost

Plan: `_plans/m14_mpc_remaining_zero_plan.md`.

## Preparation

- Confirmed the earlier 21-episode pilot completed at 2026-10-09 05:27 UTC.
  H60 six-block mean TTS: projected Adam 66.63, L-BFGS-B 66.55, CEM 67.35 veh h.
- Preserved the original pilot runner and solver source snapshots after checking
  their hashes against its frozen manifest.
- Extended the runner with an explicit `remaining_zero` suite, containing all
  three solvers and both control parameterizations. Outputs use a new folder.
- Added real-model checks for the shrinking horizon and absence of a terminal
  penalty, including the final two control steps. Verification is in progress.

No new SUMO performance results are available yet.

## Verified and launched (2026-10-09 05:49 UTC)

- All parity checks passed with zero observed objective difference from the
  original cost at k=0, 20, 118. Effective horizons were 120, 100, 2 steps.
- Confirmed the objective equals the sum of running costs with terminal weight
  exactly zero. Directional derivative discrepancy was below 0.001 using the
  check's normalized error measure. All six real-model solver smoke checks
  returned feasible plans no worse than the shared starting candidates.
- Optimizer regression tests: 11 passed.
- Launched detached local process PID 66303; idle-sleep guard PID 66304 is tied
  to that process. A closed laptop lid can still suspend computation.
- Scope: 18 development episodes. Same three profiles, ensemble 0, prescribed
  SUMO seeds, one-second soft solver budget, and serial single-thread execution
  as the completed pilot. Estimated 35-45 minutes of awake runtime.

Progress and results live in
`m14/runs/study/mpc_remaining_zero_20261009/pilot_s0/`. Resume only after the
current process has stopped, using:

```sh
.venv-traffic-rl/bin/python m14/scripts/mpc_diag/run_comparison.py pilot --suite remaining_zero --out m14/runs/study/mpc_remaining_zero_20261009/pilot_s0
```

Next: compare paired per-profile TTS and solve times against the completed
H60/terminal-0.5 pilot; disclose that both horizon and terminal cost changed.

## Live check (2026-10-09 06:26 UTC)

17/18 episodes complete; PID 66303 is alive, processing the final CEM six-block
episode (profile 2), step 50/120. Approximate remaining awake runtime: 1-2 min.
Completed three-profile mean TTS (veh h), previous H60/terminal-0.5 -> remaining/0:

| Configuration | H60 / terminal 0.5 | Remaining / terminal 0 |
|---|---:|---:|
| Projected Adam free | 150.30 | 156.80 |
| Projected Adam six blocks | 66.63 | 67.62 |
| L-BFGS-B free | 71.52 | 95.66 |
| L-BFGS-B six blocks | 66.55 | 67.09 |
| CEM free | 179.04 | 158.04 |

CEM six-block mean is pending its third episode; do not compare its partial
two-profile average with the three-profile references. No completed episode
missed the 30-second control deadline. These results do not isolate horizon
effects, because terminal weight changed too; all remain development pilots.

## Completed (2026-10-09 06:27 UTC)

All 18 episodes completed successfully in 2249.12 seconds (37.49 minutes).
Final CEM six-block mean TTS is 74.90 veh h, versus 67.35 in the H60/terminal-0.5
pilot. Its last profile (2) had TTS 25.0177 veh h. All other completed means
above are unchanged. No 30-second control deadline misses occurred.

The best remaining/zero configuration in this pilot is six-block L-BFGS-B,
67.09 veh h, compared with 66.55 for H60/terminal-0.5 six-block L-BFGS-B.
There is no demonstrated benefit of the combined longer-horizon/zero-terminal
change for the strongest blocked configurations at the fixed solve budget.
This does not establish horizon inferiority or statistical equivalence; it is
three profiles, one ensemble, and one prescribed SUMO seed per profile.
Final aggregates are saved in `summary.json`; full episodes and traces remain
available for paired diagnostics. No paper results were updated.

The user subsequently requested the same remaining-horizon experiment with
terminal coefficient 0.5. That run is tracked in
`_progress/m14_mpc_remaining_terminal_progress.md`. Before extending the runner,
its zero-terminal-version source and solver were archived under this run's
`source_snapshot/` after verifying their original manifest hashes. The current
runner deliberately cannot resume this older completed manifest in place.
