# Plan: Projected Adam MPC repeated test-set evaluation

User requested no terminal cost, the full remaining horizon, Projected Adam
with free actions and six blocks, evaluated again on the study test set.

## Frozen protocol

- Reuse the original paper MPC's three ensembles from its request manifests:
  seed 0 round 5, seed 1 round 5, seed 2 round 4. Do not retrain or select models.
- Two fixed controller configurations: Projected Adam, H=120 clipped to 120-k,
  terminal_weight=0, either one action per future step or six constant blocks.
  Apply the first 30-second action and replan after the next observation.
- Preserve the pilot's one-second soft wall budget, learning rate 0.1, maximum
  300 updates, four starting candidates, best evaluated feasible iterate,
  surrogate/queue dynamics, correction, and perfect demand forecasts.
- For each configuration and ensemble: 30 ID profiles and 12 OOD profiles,
  each with SUMO seeds 100/101/102. Thus 90 ID + 36 OOD = 126 episodes, and
  2 configurations * 3 ensembles * 126 = 756 episodes overall.
- No test-based hyperparameter or checkpoint selection. This is a repeated
  benchmark: earlier exploratory MPC work examined five profiles from this
  test set, so it is not an untouched confirmatory evaluation.

## Execution and reproducibility

Use three parallel local workers, one per ensemble, with one Torch/BLAS thread
each and paired variant order alternating across scenarios. This retains the
pilot's hardware/software; the 10-core Mac has headroom for three workers.
Record actual iterations and solve times because wall-budgeted optimization is
load dependent. No GPU is required. Colab remains an optional future execution
destination; this launch uses the existing local environment.

Verify all three ensembles on development data before test execution. Freeze
the exact job list, profiles, settings, configuration, software, and source/model
hashes in a manifest. Save source snapshots and per-episode trajectories,
states, plans, metrics, and optimization traces. Use separate SUMO network
directories, worker/supervisor locks, status files, and completed-result checks
to support resuming interrupted runs. Use a process-scoped idle-sleep guard.
Estimate initial runtime at 9-11 awake hours for three parallel workers, then
refine from actual episode throughput.

## Reporting

Use actual SUMO `tts_veh_h`, not negative reward or predicted objective. Queue
columns use one-second `episode_queue_mean` and `episode_queue_max`. Average
episodes within each ensemble/split, then report mean and sample SD across
the three ensemble means. Do not publish a final aggregate for incomplete
groups. Report online solve times separately and exclude final test episodes
from training/tuning costs. No paper edit is part of this execution request.

Artifacts: `m14/runs/study/mpc_projected_adam_test_20261009/`.
Entry points: `m14/scripts/mpc_diag/run_test_comparison.py` and
`summarize_test_comparison.py`.
