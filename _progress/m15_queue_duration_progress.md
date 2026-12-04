# M15 boundary-only DeepONet queue duration

On the 192 fresh high-load SUMO runs, adding congestion examples reduced mean absolute error in sustained queue duration from 3.64 to 3.02 minutes across all runs, and from 5.65 to 4.71 minutes among the 118 true queues. Fine-tuning for the same number of updates using earlier data gave 3.49 and 5.29 minutes, respectively. We verified identical exit-flow predictions for both density fits and both calibrated fits at every interval across 485 evaluation runs (58,200 intervals). Fresh high-load exit-flow relative L2 was 4.47%.

![Held-out duration scatter and three queue traces](figures/m15_queue_duration/queue_duration.png)

## Results

The three values in each table cell give the original ensemble, the duration-trained earlier-data control, and the duration-trained ensemble using additional congestion data. Both fitted models use the same development-selected 75% trained / 25% original density blend. Errors in the table average over all true queues, including misses. The two fresh subgroups partition the first row.

| Evaluation | True queues / runs | Queue-duration MAE (min) | Queues detected | False alarms | Exit-flow rel. L2 |
|---|---:|---:|---:|---:|---:|
| Fresh high-load, all | 118 / 192 | 5.65 / 5.29 / 4.71 | 97 / 99 / 101 | 2 / 5 / 3 | 4.47% |
| Fresh high-load, frozen policy | 24 / 96 | 16.81 / 15.56 / 13.94 | 5 / 7 / 8 | 2 / 4 / 2 | 3.91% |
| Fresh high-load, open-loop metering | 94 / 96 | 2.80 / 2.66 / 2.36 | 92 / 92 / 93 | 0 / 1 / 1 | 5.04% |
| Archived policy, ID | 2 / 90 | 9.25 / 9.25 / 9.25 | 0 / 0 / 0 | 0 / 0 / 0 | 3.54% |
| Archived policy, OOD | 2 / 36 | 13.75 / 13.75 / 13.75 | 0 / 0 / 0 | 4 / 5 / 2 | 3.91% |
| Archived mixed-meter model test | 32 / 107 | 3.77 / 3.14 / 3.89 | 29 / 31 / 30 | 2 / 2 / 2 | 4.03% |
| Earlier fixed-meter seed stress | 44 / 60 | 2.57 / 2.43 / 2.40 | 40 / 40 / 40 | 5 / 5 / 5 | 4.89% |

On the 118 fresh true queues the observed mean duration was 31.56 minutes. The original, earlier-data control and augmented fits predicted means of 27.24, 27.94 and 28.39 minutes. Mean temporal overlap was 74%, 75% and 76%. Restricting the breakdown calculation to the seven stations from 0.8 to 1.4 km gave duration MAE of 5.61, 5.25 and 4.68 minutes. With all detectors, error in the longest uninterrupted spell fell from 5.39 to 4.50 minutes. The 95% paired bootstrap interval for the change in balanced duration MAE on fresh profiles was −0.94 to −0.19 minutes against the original and −0.71 to −0.21 against the matched earlier-data control. The bootstrap resampled profiles separately within true-queue and clear groups, then gave both groups equal weight.

Results depend strongly on the metering policy. On the 24 fresh queues under the frozen controller, mean observed duration was 19.08 minutes. The augmented fit predicted 6.44 minutes on average and detected 8 queues with 2 false alarms, compared with 5 detections and 2 false alarms for the original. On the 94 open-loop queues, the augmented fit predicted 34.00 minutes against the observed 34.75, with 93 detections. Only two open-loop runs were clear, limiting that subgroup's false-alarm estimate. The original, raw augmented and calibrated augmented models all missed the four previously observed archived-policy queues, which lasted 10.0, 8.5, 12.5 and 15.0 minutes. These include the two congested cases in the earlier field figure. The figure's fresh example is the frozen-policy true queue closest to the median duration of that subgroup, selected using SUMO alone.

The performance on older metering distributions was mixed. On the 107 archived model-test trajectories, true-queue MAE was 3.77 minutes originally and 3.89 minutes after augmentation. Whole-field relative L2 rose from 10.97% to 13.03%. Of the 60 demand profiles on this archived split, 12 also occur in training under other trajectories. All 192 fresh blind profiles were distinct and had no demand-profile overlap with training or development.

## Raw fit and development calibration

Both arms' best trained checkpoint was update 320. The raw augmented fit reduced validation balanced duration MAE from 3.47 to 2.05 minutes, but whole-field error rose from 13.49% to 15.44%, beyond the 14.83% guard. The raw earlier-data fit also narrowly exceeded the guard at 14.87%. The initial selection rule therefore retained the original model in both arms.

Before examining held-out accuracy, an additional validation-only step compared trained-density fractions of 0, 0.25, 0.5, 0.75 and 1. Both arms selected 0.75 under the same guards. The resulting augmented validation duration error was 2.53 minutes and whole-field relative L2 was 14.56%. On blind data the augmented fit had whole-field error of 16.14%, compared with 16.37% for the original. The unblended augmented fit had the best fresh true-queue MAE of 4.08 minutes and detected 103 of 118, with five false alarms. Its mean duration estimate on the 24 fresh frozen-policy queues was 8.52 minutes, and it detected ten. The calibrated version traded some duration sensitivity for whole-field accuracy and fewer false alarms.

[Calibrated augmented checkpoint](../m14/runs/m15_queue_duration/augmented/calibrated.pt) · [Raw augmented checkpoint](../m14/runs/m15_queue_duration/augmented/trained_trial.pt) · [Matched calibrated control](../m14/runs/m15_queue_duration/control/calibrated.pt) · [Development scores](../m14/runs/m15_queue_duration/development.json) · [Held-out metrics and episode durations](../m14/runs/m15_queue_duration/results.json)

## Study design

The five causal DeepONet members start from the seed-0 round-3 plant used to train the selected round-4 policy. The branch receives two histories, offered mainline demand and actual admitted ramp flow in each 30-second interval. It estimates the road state through that interval. No online detector values, future inflows, policy identifiers or traffic seeds enter the predictor. The controller stays fixed throughout this study. The downstream-flow path uses the archived five-member ensemble, so the density fit can change the GRU without changing exit-flow predictions for a given boundary history.

The earlier training pool had 680 trajectories, including 214 with sustained congestion. We generated 768 further hourly training runs. Of these, 496 had sustained congestion, including 119 of 384 frozen-policy runs, 188 of 192 constant-meter runs and 189 of 192 scheduled-meter runs. This yielded 1,448 training trajectories in the augmented arm. Separate development and blind evaluation draws used 128 and 192 fresh profiles. Every new profile has a peak offered total of at least 6,200 veh/h and at least two five-minute blocks above 5,650 veh/h in its source draw. Half the draws extend the peak for another two to five blocks, with trimming to preserve the one-hour horizon. All splits use the same challenge design. The archived test sets retain their original distributions.

Both fitted arms train the full two-layer causal GRU branch, its output projection, the density bias and a rank-16 update to the final density-trunk projection. The latter is folded into ordinary DeepONet weights for inference. Both use the same initial checkpoints, per-member random seeds, batch size of 24 and 320 optimizer updates per member. Within minibatches, sampling probabilities assign half of the mass to sustained episodes and half to clear episodes, with additional representation for the scarcer metering group within each class. The loss combines weighted density error with interval-level and episode-duration supervision. Only the training targets use the realized SUMO density. The earlier density-only MLP readout was also scored as a reference.

We selected among updates 64, 160, and 320 on development data. The score averages the absolute sustained-duration error on congested and clear runs, then averages over three groups, namely the archived validation pool, fresh frozen-policy runs and fresh open-loop runs. The development false-alarm rate may rise by at most five percentage points and field relative L2 by at most 10% relative to the original. The two training arms have identical candidate checkpoints and selection rules. A separate held-out check perturbs all future boundary values and verifies that the earlier predictions remain exactly equal.

A sustained queue requires at least ten consecutive half-minute intervals with the maximum detector density above 30 veh/km/lane. We count every interval in each qualifying spell, accumulate multiple spells and stop at the one-hour horizon. The duration error on true queues includes missed queues with zero predicted minutes. Temporal overlap is the mean intersection divided by union of the sustained SUMO and model intervals on true queues. A matching episode flag alone does not establish correct timing.

## Reproduction

Run the following commands from the repository root with the archived M15 runs and the earlier merge-density experiment available. Installation uses the repository traffic environment with SUMO and libsumo.

```sh
export PATH="$PWD/.venv-traffic-rl/bin:$PATH"
study=m14/experiments/m15_busy
python "$study/queue_duration_rollouts.py"
for arm in control augmented; do
    for member in 0 1 2 3 4; do
        python "$study/queue_duration_train.py" "$arm" --member "$member"
    done
done
python "$study/queue_duration_train.py" select
python "$study/queue_duration_eval.py"
```

For inference, include the frozen M15 source and experiment directory on the Python path. Load the reported checkpoint with `DurationDeepONet.load(path)` and call `predict(mainline_vph, admitted_ramp_vph)` on physical-unit arrays of shape (episodes, 120). Outputs are in veh/km/lane at 19 stations and veh/h at the exit. The checkpoint verifies the original archive weights by hash. Full-hour batched evaluation uses only causal inputs at each time.

[Training and selection](../m14/experiments/m15_busy/queue_duration_train.py) · [Model and queue metrics](../m14/experiments/m15_busy/queue_duration_model.py) · [SUMO generation](../m14/experiments/m15_busy/queue_duration_rollouts.py) · [Held-out evaluation](../m14/experiments/m15_busy/queue_duration_eval.py) · [Experiment plan](../_plans/m15_queue_duration_plan.md)
