# Plan: repeated full MPC evaluation on the v6e Colab host

The user authorized the full remaining-horizon, zero-terminal-cost Projected
Adam comparison (free actions and six blocks), and requested accelerator Colab
hosts to reduce elapsed time. The allocated v6e host has 44 available CPU threads
and about 173 GiB RAM; a 12-process snapshot probe completed without substantial
contention. The calculation remains on the host CPU.

- Build a separate portable launcher that partitions the same 756 jobs across
  12 independent single-thread workers. Preserve checkpoints, objective,
  one-second solver budget, control settings, ID/OOD jobs, and raw artifacts.
- Create a new hardware-specific manifest and directory; never import or pool
  partial results from the ongoing local run. Different CPU speed changes the
  number of optimizer updates under the existing wall-clock limit.
- Validate deterministic disjoint job coverage, source/model provenance,
  portability, resumability and summary handling. Run preflight on development
  inputs in Colab before launching test episodes.
- Upload only required code/configuration/checkpoints and verify bundle hashes.
  Keep dependency and hardware metadata. Save per-job results and live status;
  zip the complete artifacts for download when finished.
- Launch foreground in the existing v6e runtime, verify real episode progress,
  and estimate completion from actual episode timings. Keep the local evaluation
  running until the cloud run is established and its evidence is preserved.

No paper edits or tuning based on test outcomes are part of this task.

2026-10-09 update: user explicitly requested all ongoing evaluation be on Colab.
Verify cloud progress, stop the duplicate Mac process tree, retain the local
partial run as a separate archived result set, and continue the existing cloud
job without restarting or pooling hardware-specific results.
