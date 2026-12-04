# Progress: repeated full MPC evaluation on v6e Colab

Plan: `_plans/m14_mpc_colab_test_plan.md`.

- v6e host probe completed: AMD EPYC 9B14, 44 available CPU threads, about
  173 GiB RAM. Twelve independent probe workers completed in 17.30 seconds,
  versus 15.30 seconds for three workers. This is a snapshot timing probe,
  not a full SUMO episode throughput measurement.
- Prepared a separate 12-worker evaluation launcher and portable bundle.
- Existing local three-worker evaluation remains active and unchanged.

## Verified cloud launch: 2026-10-09 02:13 PDT / 09:13 UTC

- Nine focused wrapper tests and compilation passed. Independent review verified
  exact disjoint coverage: 12 workers, each with 63 jobs (45 ID and 18 OOD),
  across all three ensembles and both fixed action parameterizations.
- Uploaded and verified the 54,471,814-byte bundle (SHA256
  `6e54afeaa7d71a90416b5d9db2c8969287e729bc9feb2173d6ad53a924013527`).
  All 73 bundled file hashes and the original 67 frozen dependencies match.
- All six development-only preflight checks passed in Colab: finite feasible
  plans, full remaining horizon, and zero terminal cost.
- The notebook's evaluation cell visibly reports `running`, 12 active workers,
  zero completed at startup, and no failed shards. The final summary/export cell
  was queued at 02:14 PDT. An earlier 0-result preparation archive is stale and
  must not be mistaken for the final export; the queued exporter replaces it.
- Same one-second soft solver budget; no test-driven tuning. Separate cloud
  fingerprint: `306d7eb27e007fc2dc4ed0ea7c02fc5a2690e13ecdf7cd66403630a3be744d42`.
  Cloud and local episodes will not be pooled because software and CPU speed
  differ, affecting update counts and actions under a wall-clock budget.
- Cloud environment: Linux, Python 3.13.16, Torch 2.9.0+cpu, NumPy 2.1.3,
  SciPy 1.16.3, SUMO/TraCI/sumolib 1.27.1, 44 CPU threads. TPU itself is unused.
- Local evaluation at 02:13 PDT: 132/756 completed, all three workers active.
  Both runs retain per-episode results and traces. No paper results changed.

Notebook: https://colab.research.google.com/drive/1U6x6qY69tr7om8-mgghlzxXxijOQr8wi?authuser=1

Cloud root: `/content/traffic-surrogate-rl-fulltest`.
Run: `m14/runs/study/mpc_projected_adam_colab_v6e_20261009` beneath that root.
Final ZIP: `/content/mpc_projected_adam_colab_v6e_20261009_results.zip`.
Initial estimate: about 2-3 hours; awaiting first full episodes to verify pace.

## Startup recovery at 02:17 PDT

- Eleven first-wave episodes completed by 2.5 minutes. Shard 01 failed before
  producing a result: SUMO/TraCI could not connect to localhost:35093 in 61
  tries. Its log contained no more specific SUMO error. This is a startup
  failure; a port race or stalled launcher is plausible but not established.
- Read-only review confirmed isolated per-job networks/routes and disjoint
  shard identities. No shared output-path collision was found.
- Gracefully stopped the cloud supervisor through SIGINT. Completed results
  remain saved. A process inventory afterward found no remaining command for
  this cloud run. Resumed the same notebook cell, code, and manifest at 02:17;
  the supervisor again reports 12 active workers and no failed shards.
- The old failed attempt remains in worker/supervisor logs for provenance.
  No source, optimization settings, checkpoints, or test outcomes were edited.
- At 02:18 PDT, direct per-worker status confirms all 12 workers progressing
  at control step 40/120, including recovered shard 01. Eleven completed
  episodes were retained and recognized after resume. No new failure reported.
  Final summary/export is queued after the running evaluation cell. Expected
  remaining elapsed time is roughly 2.5-3 hours if the present pace continues.
- Latest local backup status: 138/756 (18.3%), all three workers running.

## Colab-only execution, 2026-10-09 03:19 PDT

- User requested all ongoing evaluation move off the Mac. Verified the existing
  Colab output advanced to 323/756 completed at 62 minutes after its recovery,
  with 12 active workers and no failed shards. Continuing this existing cloud
  run; no new jobs or duplicate cloud run launched. Estimated remaining time
  about 85 minutes (roughly 1.5 hours), based on observed throughput.
- Sent SIGINT individually to local workers 69411/69412/69413 after confirming
  identities. All three exited through cleanup; the supervisor 69409 and sleep
  guard 69410 also exited. Verified no processes remained in process group
  69409 and no remaining guard. No escalation to TERM/KILL was required.
- Preserved all 222 local completed result files and incomplete traces.
  `intentional_stop.json` in the local run records the request, before/after
  status, signals, cloud verification, and process-exit verification. The
  unchanged runner labels KeyboardInterrupt as `failed`; this is an intentional
  stop, not a newly discovered controller failure. Local partial results remain
  separate from the complete cloud evaluation.
- Both action parameterizations and all three ensembles are covered by the
  cloud's original frozen 756-job list. Only cloud workers now perform the
  evaluation. The notebook's final summary/export cell remains queued.

## Monitoring enabled

At the user's request, created active thread heartbeat automation
`monitor-colab-mpc-evaluation`, scheduled every 10 minutes. It checks live cloud
progress and errors, stays quiet during ordinary progress, and reports
completion or actionable problems. On completion it verifies 756 unique jobs
and the cloud fingerprint, retrieves the final evidence archive, reports results,
and disables itself. It must not resume the intentionally stopped Mac run.

## Heartbeat check, 2026-10-09 03:31 PDT

Live notebook output advanced from 323 to 383/756 completed (50.7%), at 73.5
minutes after recovery. Recent half-minute status lines show continued episode
advancement, 12 active workers, and no failed shards. Final summary/export cell
has no output yet and remains pending. No intervention needed; no local restart
or experiment changes. Ordinary progress, so no user notification.

## Heartbeat check, 2026-10-09 03:41 PDT

Live notebook output advanced to 431/756 completed (57.0%), at 83.5 minutes
after recovery, up 48 episodes since the previous check. Recent output shows
12 active workers, no failed shards, and continuing progress. Final export is
still pending with no output. No intervention or user notification needed.

## Heartbeat check, 2026-10-09 03:51 PDT

Live notebook output advanced to 489/756 completed (64.7%), at 93.5 minutes
after recovery, up 58 episodes since the previous check. Twelve workers remain
active, with no failed shards and recent episode advancement. Final summary
and export remain pending. No intervention or user notification needed.

## Heartbeat check, 2026-10-09 04:01 PDT

Live notebook output advanced to 539/756 completed (71.3%), at 103.5 minutes
after recovery, up 50 episodes since the previous check. All 12 workers remain
active with no failed shards. Recent half-minute status lines show ongoing
completion; final summary/export remains pending. No intervention or user
notification needed.

## Heartbeat check, 2026-10-09 04:11 PDT

Live notebook output advanced to 587/756 completed (77.6%), at 113.5 minutes
after recovery, up 48 episodes since the previous check. All 12 workers remain
active with no failed shards and recent completed-episode advancement. Final
summary/export has no output yet. No intervention or user notification needed.

## Heartbeat check, 2026-10-09 04:21 PDT

Live notebook output advanced to 644/756 completed (85.2%), at 123.5 minutes
after recovery, up 57 episodes since the previous check. All 12 workers remain
active with no failed shards and recent completed-episode advancement. Final
summary/export is still pending. No intervention or user notification needed.

## Heartbeat check, 2026-10-09 04:31 PDT

Live notebook output advanced to 694/756 completed (91.8%), at 133.5 minutes
after recovery, up 50 episodes since the previous check. All 12 workers remain
active with no failed shards and recent episode advancement. Final summary
and export remain pending. No intervention or user notification needed.
## Heartbeat check, 2026-10-09 04:41 PDT

Live notebook output advanced to 743/756 completed (98.3%), at 143.5 minutes
after recovery, up 49 episodes since the previous check. Twelve workers still
report active with no failed shards and recent episode advancement. Thirteen
episodes remain; final summary/export has no output yet. No intervention or
user notification needed. Next check should verify completion and retrieve
the final archive rather than the earlier preparation archive.


## Completion verified and results retrieved, 2026-10-09 04:54 PDT

- Colab finished all 756/756 manifest jobs at about 04:44 PDT, with zero active
  workers and no failed shards. Final resumed execution took 8,790.66 seconds
  (146.51 minutes); this excludes the earlier startup/recovery attempt.
- Downloaded the final 137,307,410-byte archive via Colab Files. SHA256:
  `9f1f1d662dbdb2091633ae4b9fa8fcaad1ab472bed2f93a923de41d5563305df`.
  Verified all 3,180 exported file hashes, all 756 unique episode identities,
  and cloud fingerprint
  `306d7eb27e007fc2dc4ed0ea7c02fc5a2690e13ecdf7cd66403630a3be744d42`.
- Saved archive and extracted evidence under `m14/runs/imports/colab_mpc_20261009/`.
  `verification_local.json` records the audit. Recomputed all summary groups:
  traffic metrics agree exactly; two summed timing values differ only by
  floating-point rounding (within 1e-12 relative tolerance).
- Final TTS (veh h), mean plus/minus sample SD across ensemble seeds 0/1/2:
  six blocks ID 47.03 +/- 0.32, OOD 54.88 +/- 0.45;
  free actions ID 70.92 +/- 6.25, OOD 78.38 +/- 9.74.
  Each variant has 90 ID and 36 OOD episodes per ensemble seed. Mean solve time
  is about 1.09 seconds per action for both variants.
- Both variants used the full remaining horizon and zero terminal cost. The
  existing one-second soft solver budget remained unchanged. No Mac partial
  episodes were pooled; no paper files or experiment settings were changed.
- Paused heartbeat `monitor-colab-mpc-evaluation` after verification and
  retrieval. Completed results will be reported in this chat.
