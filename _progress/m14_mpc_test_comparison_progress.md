# Progress: Projected Adam MPC repeated test-set evaluation

Plan: `_plans/m14_mpc_test_comparison_plan.md`.

## Preparation

- Audited the paper protocol: 90 ID and 36 OOD episodes per ensemble; ensemble
  seeds 0/1 use round 5 and seed 2 uses round 4. Both requested variants require
  756 episodes total.
- Added a dedicated full-test runner rather than changing the finished pilot
  runs. It freezes the job list, verifies all ensembles on development inputs,
  runs three single-thread workers, persists traces/results and supports resume.
- Added an independent summary script with identity/fingerprint checks, exact
  per-seed averaging, sample SD, and incomplete-result safeguards.
- Preparing verification and focused tests. No test episodes launched yet.

## Verified and launched (2026-10-09 07:35 UTC / 00:35 local)

- All 28 focused tests passed, covering optimization, exact 756-job coverage,
  paired variant identities, fingerprint/resume guards, and complete/incomplete
  three-seed aggregation. The strengthened resume tests also passed afterward.
- Development-only preflight passed on all three ensembles and both variants:
  finite feasible plans, no objective worse than the shared initial candidates,
  shrinking horizons checked at k=0/20/119, and objective equal to running-cost
  sum with terminal weight exactly zero. Checkpoint/config/source hashes and
  source snapshots are frozen in the run folder.
- Launched local supervisor PID 69409 with idle-sleep guard PID 69410. Three
  single-thread workers run in parallel, one per ensemble, alternating the two
  fixed variants across paired ID/OOD scenarios. Initial estimate: 9-11 awake
  hours. This uses the same local software/hardware as the pilots; no Colab run
  or GPU allocation was needed.
- Source review found no initial-launch blocker. Resume refuses to launch
  duplicates if any previous worker still holds its lock. Completed episodes
  must have matching identities/fingerprints and saved rollout/trace artifacts.

Run folder: `m14/runs/study/mpc_projected_adam_test_20261009/`.
The top-level `status.json` includes worker PIDs, completed counts, current jobs,
and control-step progress. Each worker saves a status file and log. Episodes
retain `result.json`, `rollout.npz`, `trace.json`, and partial traces while active.
The supervisor generates `summary.json` and `summary.md` when workers finish.

Resume only after the previous supervisor and workers have stopped:

```sh
.venv-traffic-rl/bin/python m14/scripts/mpc_diag/run_test_comparison.py run --out m14/runs/study/mpc_projected_adam_test_20261009
```

Read validated partial summaries without changing the run:

```sh
.venv-traffic-rl/bin/python m14/scripts/mpc_diag/summarize_test_comparison.py --out m14/runs/study/mpc_projected_adam_test_20261009
```

The idle-sleep guard does not prevent lid-close sleep. Test outcomes will not
be used to change either controller during this evaluation. No paper rows have
been edited.

## Live check 2026-10-09T08:53:15.098459+00:00

- 105/756 completed; three seed workers active, 35 completed per seed. Supervisor and awake guard alive.
- Read-only log audit found no tracebacks, exceptions or failed episodes. Mean completed episode wall time is about 131.3 seconds, implying roughly 7.9 hours remaining at the present three-worker pace.
- A100 host CPU timing is complete in the separate Colab timing progress file. The v6e TPU runtime has now connected (about 173 GiB host RAM); its unchanged CPU probe is being prepared. No test outcomes or protocol settings were changed.

## Live check 2026-10-09 02:18 PDT / 09:18 UTC

- Local run remains healthy: 138/756 completed, 46 per seed, three active
  workers at control step 100/120 with no worker exit.
- A separate 12-worker Colab evaluation is now running on the v6e host CPUs.
  Its startup failure was recovered using unchanged-code resume, retaining 11
  completed cloud episodes. All 12 cloud workers subsequently reached step
  40/120. See `_progress/m14_mpc_colab_test_progress.md` for provenance.
- Local and cloud result sets remain separate; no paper results changed.

## Intentionally stopped, 2026-10-09 03:19 PDT

At the user's request, all remaining evaluation is now on the existing Colab
run. Cloud progress was verified at 323/756 with 12 active workers and no failed
shards. Local workers were interrupted via SIGINT and cleaned up SUMO; verified
supervisor, workers, SUMO children, and sleep guard exited. All 222 completed
local results remain saved. See `intentional_stop.json` in the run directory
for the stop audit. The runner's `failed` status is due to intentional
KeyboardInterrupt. Do not automatically resume this local run or pool its
partial results with Colab outputs.
