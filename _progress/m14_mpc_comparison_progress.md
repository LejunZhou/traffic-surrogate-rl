# Progress: controlled comparison of MPC design choices

Date: 2026-10-08.
Plan: `_plans/m14_mpc_comparison_plan.md`.

## Completed

- Inspected the previous MPC diagnosis report and retained JSON results.
- Confirmed the exploratory pilot used five selected test profiles, one ensemble,
  and one SUMO seed; its results cannot replace the full Table II evaluation.
- Inspected the diagnostic controller and runner. Existing variants cover Adam
  and CEM; the runner currently selects profiles from `test.json`.
- Drafted a staged comparison of solvers, control representations, horizon, and
  terminal cost, with matched computation budgets and validation-only selection.

## Status before launch

No new controller implementation, SUMO runs, paper edits, or Table II changes
were made. The protocol is proposed, not an executed experiment. Next work is
to implement the common solver interface and development runner, verify parity,
and run an isolated timing pilot before committing to the full evaluation.

The previously inspected test profiles must be disclosed as exploratory data;
fresh evaluation profiles are needed for a confirmatory claim after selection.

## Launch-readiness check

Verified locally on 2026-10-08: SUMO 1.27.1 runs, PyTorch 2.13.0 imports, and
all three saved ensemble directories contain manifests and five `best.pt`
member checkpoints each. Profile files contain 18 validation, 30 test, and
12 OOD profiles. This checks file availability, not full model-load parity.
SciPy is not installed in `.venv-traffic-rl`, so L-BFGS-B needs that dependency.
No dependency installation or experiment was launched during this check.

## Launch (2026-10-08)

- User authorized execution with "start it".
- Installed SciPy 1.17.1; implemented a separate shared-objective comparison
  controller with projected Adam, L-BFGS-B, CEM, and the historical MPC reference.
- Added a portable validation runner with immutable manifests, source/model
  hashes, per-step state/plan/optimization traces, timing, results, and resumable
  completed episodes. A failed run writes a traceback into `status.json`.
- Verification: objective parity at horizons 20/60 and steps 0/20 differed by
  at most 1.91e-6 veh h in the first check. Directional gradients agreed within
  the declared tolerance. All six real-model solver smoke checks were feasible
  and retained objectives no worse than their starting candidates. The final
  verification is saved in `verification.json` with the exact source hashes.
- Tests: `pytest -q m14/tests/test_mpc_comparison.py`: 11 passed, covering
  constrained quadratic optima, boundary feasibility, zero-budget fallbacks,
  seeded CEM reproducibility, and shrinking-horizon warm starts.
- Launched detached local process PID 64533 at approximately 23:34 UTC.
  Confirmed live SUMO progress: first episode reached step 30/120. Initial
  scope is 21 development episodes, not final evaluation: seven configurations
  on validation profiles 17/8/2, ensemble 0. One CPU thread and one worker;
  new solvers use a one-second soft wall budget per decision.

Artifacts: `m14/runs/study/mpc_comparison_20261008/pilot_s0/` contains
`manifest.json`, `verification.json`, `status.json`, `pilot.log`, and episode
directories. Finished episodes have `result.json`, `rollout.npz`, and
`trace.json`; the active episode periodically saves `trace.partial.json`.

Resume the same run after interruption with:

```sh
.venv-traffic-rl/bin/python m14/scripts/mpc_diag/run_comparison.py pilot --out m14/runs/study/mpc_comparison_20261008/pilot_s0
```

Do not run a second copy while the recorded process is active. The runner
rejects changed source/environment hashes or a changed experiment manifest.
Next: inspect the completed pilot for latency and termination patterns before
expanding to all 18 validation profiles, horizon/terminal ablations, and seeds
1/2. No paper results have been changed.

## Live check (2026-10-09 05:14 UTC / Oct 8 evening local time)

Process 64533 remains alive; 15/21 episodes have completed and CEM free-action
evaluation is running. Completed three-profile means (veh h): original 169.43,
projected Adam free 150.30, projected Adam six-block 66.63, L-BFGS-B free 71.52,
L-BFGS-B six-block 66.55. These are development pilot means for one ensemble,
not final benchmark results. No completed episode missed a 30-second control
deadline. The historical reference also has a shorter horizon, so improvements
relative to it cannot be attributed exclusively to the solver.

The Mac slept repeatedly during the run, confirmed by `pmset` sleep/wake logs;
the latest lid/activity wake was 22:13 local time. Active elapsed time was
about 26 minutes despite several hours of calendar time. Started a process-
scoped `caffeinate -i -w 64533` guard to prevent idle sleep until the pilot exits.
This does not prevent sleep from closing the lid. Remaining six CEM episodes
are estimated at roughly 12-15 minutes of awake runtime. Episode wall times
that span sleep are not suitable estimates of uninterrupted computation time;
use recorded per-decision timings and disclose the interruptions.

## Pilot completion

All 21 episodes completed at 2026-10-09 05:27 UTC. Final three-profile CEM
means: free actions 179.04 veh h, six blocks 67.35 veh h. Other means are as
above. These are still ensemble-0 development results, not Table II results.
The user subsequently requested the entire remaining episode with zero
terminal cost; that new run is tracked in
`_progress/m14_mpc_remaining_zero_progress.md`.

The runner was extended with explicit suites after this pilot finished. Exact
prior runner/solver source copies are preserved under this run's
`source_snapshot/` directory and match the hashes in its original manifest.
The new runner intentionally cannot resume the old frozen manifest in place.
