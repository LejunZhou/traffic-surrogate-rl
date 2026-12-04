# Three-lane DeepONet merge-density experiment

The seed-0 DeepONet has a measurable blind spot around the 1.3 km merge. A density-only readout improved the errors on dense cells but gave mixed results on the whole merge region. Adding one detector reading from the previous interval improved the merge-region estimate in all four evaluations. The original exit-flow predictions were bit-for-bit identical for all three methods across 35,160 held-out 30-second intervals.

![Two held-out policy episodes with density fields and the common exit-flow prediction](figures/m15_merge_density/held_out_fields.png)

## What causes the underestimate

- Dense examples were scarce precisely where the controller was evaluated. Of the 482 original training runs, 127 had sustained breakdown, but only 32,339 of 1,098,960 detector-time cells (2.94%) exceeded 30 veh/km/lane. In the 54 round-3 policy rollouts, only one had sustained breakdown, with 118 of 123,120 cells (0.096%) above 30. The original objective sampled 512 cells per episode and already assigned triple weight to density above 25 at stations through 1.4 km. Its checkpoint rule minimized the sum of whole-field density and exit-flow relative L2. These choices give the timing and duration of a localized jam modest influence.
- Averaging five models can dilute an individual warning. On ID profile 16, seed 102, one member peaked at 40.0, four peaked below 19, and the ensemble mean field peaked at 20.0. On ID profile 6, seed 100, even the highest member peak was 26.8 against SUMO's 35.7. OOD profile 1, seed 100, gave an even clearer ensemble-wide miss, with all member peaks below 20 against SUMO's 38.9.
- The two observed inputs do not uniquely determine realized breakdown. We ran 12 independently drawn high-load profiles under fixed metering with five microscopic SUMO seeds each. Of 120 within-profile seed pairs, 42 had identical offered mainline and admitted ramp flow for all 120 intervals. Four of those pairs disagreed on sustained breakdown, all on the same profile. For profile 3700010, seed 7101 broke down at minute 36.5 and seed 7105 did not sustain a jam. This establishes ambiguity for at least one input history. The paired design does not isolate which microscopic vehicle interactions caused the divergence.
- The density target measures mean through-lane occupancy at each detector. At the merge, the implementation excludes the extra acceleration lane. Exit flow counts all vehicles leaving the downstream boundary in an interval. A downstream count does not identify the distribution of vehicles across upstream stations or lanes.

## Experiment and selection

We retained the five-member seed-0 round-3 plant and the chosen round-4 PPO policy. Both corrections were fitted on complete station grids. The first predicts an additive density correction with a small MLP. It uses the original ensemble's current density field, causal lags and moving averages of the two boundary flows, and accumulated load above fixed thresholds. The exit-flow calculation uses the original ensemble throughout. The second adds a ridge-regression correction from the recent discrepancy between predicted and measured density at one detector. An estimate for interval k sees measurements only through k−1. It needs a continuing stream of real or SUMO detector observations and has no stand-alone future-rollout interpretation.

The boundary experiment used the 482 original training trajectories, 54 round-3 trajectories, and an optional 144 new high-load trajectories drawn by offered demand alone. The new batch included 86 sustained breakdowns, fixed meters and the archived controller. We compared hot-cell loss weights of 1, 3 and 8 with and without augmentation. We selected on the 103 archived validation trajectories and 48 fresh high-load development profiles. Candidates had to reduce merge RMSE on both and keep each whole-field relative L2 within 1% of its baseline value. The selection score averaged normalized merge RMSE and hot-cell RMSE across both sets. The chosen fit used augmentation, weight 3 and epoch 16 (training seed 1202). The development hot-cell RMSE fell from 5.38 to 4.76 on the archived split and from 8.49 to 7.99 on the fresh split. With weight 3 and no extra data, the best qualifying pair was 5.16 and 8.36. Neither weight-8 variant passed both validation guards at any evaluated epoch.

We selected the detector and ridge penalty on the same two development sets, comparing 1.1, 1.2 and 1.3 km and penalties 0.05 and 1.0. The selected site is 1.2 km, 100 m upstream of the merge, with penalty 0.05. Both choices were fixed before comparing their held-out predictions. The original 107 model-test runs cover 60 distinct profiles, 12 shared with training under other trajectories. All 30 policy ID profiles, all 12 policy OOD profiles and all 12 repeated-seed stress profiles have distinct boundary demand profiles from the correction-training data. This study evaluates one controller seed and frozen SUMO trajectories.

## Held-out results

RMSE uses seven stations from 0.8 through 1.4 km and has units of veh/km/lane. Hot-cell RMSE restricts the calculation to cells where SUMO exceeds 30. Whole-field and exit-flow errors are mean per-episode relative L2. Each triplet gives original DeepONet, boundary-only correction and lagged-detector estimate in that order.

| Evaluation | Runs | Merge RMSE | Hot-cell RMSE | Whole-field relative L2 | Exit-flow relative L2, all three |
|---|---:|---:|---:|---:|---:|
| Archived model test, mixed meters | 107 | 2.84 / 2.82 / 2.28 | 6.02 / 5.34 / 5.00 | 10.97 / 10.85 / 9.98% | 4.03% |
| Frozen controller, ID | 90 | 1.23 / 1.26 / 1.12 | 17.95 / 17.08 / 13.60 | 7.57 / 7.65 / 7.40% | 3.54% |
| Frozen controller, OOD | 36 | 3.96 / 3.54 / 2.00 | 16.13 / 15.90 / 9.14 | 15.58 / 14.74 / 10.67% | 3.91% |
| Fresh high-load, fixed meter | 60 | 3.98 / 4.22 / 3.44 | 5.71 / 5.62 / 4.89 | 16.97 / 17.38 / 15.12% | 4.89% |

Excluding the observed detector entirely, OOD merge RMSE across the six remaining stations was 3.68 / 3.22 / 2.03. On ID the corresponding values were 1.23 / 1.24 / 1.15. With 10,000 paired bootstrap resamples of the 12 OOD profiles, keeping all three traffic seeds together, the 95% interval for the detector-assisted change versus the original was −3.23 to −0.48 veh/km/lane. For the boundary-only correction it was −0.88 to +0.30. These intervals describe variation across this small profile set.

| Evaluation | True breakdowns | Detected by original / boundary / detector | False alarms, original / boundary / detector |
|---|---:|---:|---:|
| Archived model test | 32 | 29 / 29 / 29 | 2 / 2 / 0 |
| Frozen controller, ID | 2 | 0 / 0 / 0 | 0 / 0 / 0 |
| Frozen controller, OOD | 2 | 0 / 0 / 0 | 4 / 1 / 0 |
| Fresh high-load, fixed meter | 44 | 40 / 40 / 40 | 5 / 5 / 0 |

In the earlier OOD figure example, SUMO reached 38.0 veh/km/lane. The original, boundary-only and detector-assisted estimates peaked at 22.5, 23.4 and 39.7. The detector-assisted field exceeded 30 in 13 intervals against 30 in SUMO. It also underestimated the upstream extent. In the ID example, the corresponding peaks were 35.7 in SUMO and 20.0, 20.8 and 31.3 in the three estimates. The detector-assisted model exceeded 30 in three intervals against 21 in SUMO. Neither prediction met the required ten consecutive intervals in either episode.

## Reproduction

Run these commands from the repository root with the archived three-lane run available. They reuse stored SUMO trajectories and raw ensemble predictions when present. The rollout driver checks all 126 archived policy replays against the logged TTS, return, peak, jam steps, cumulative served count and mean action. The evaluation compares every exit-flow value exactly and checks that changing future detector observations leaves earlier estimates unchanged.

```sh
export PATH="$PWD/.venv-traffic-rl/bin:$PATH"
python m14/experiments/m15_busy/merge_density_rollouts.py
python m14/experiments/m15_busy/merge_density_study.py train
python m14/experiments/m15_busy/merge_density_observer.py fit
python m14/experiments/m15_busy/merge_density_study.py evaluate
python m14/experiments/m15_busy/merge_density_observer.py evaluate
python m14/experiments/m15_busy/plot_merge_density.py
```

For direct Python imports, include the frozen source and the experiment directory on `PYTHONPATH`, in that order. The saved inference interfaces are `CorrectedM15.load(checkpoint, ensemble_dir).predict(mainline, admitted_ramp)` and `MergeDetectorObserver.load().predict(mainline, admitted_ramp, detector_density)`. Supply physical-unit arrays shaped (episodes, 120). Both return density shaped (episodes, 19, 120) and exit flow shaped (episodes, 120). The source verifies the original five checkpoint hashes when loading the correction. A second fit from the recorded inputs reproduced both fitted heads and all eight held-out density arrays exactly. PPO used the archived controller throughout.

[Boundary-only checkpoint](../m14/runs/m15_merge_density/selected.pt) · [Detector coefficients](../m14/runs/m15_merge_density/observer.npz) · [Validation sweep](../m14/runs/m15_merge_density/development.json) · [Per-episode boundary results](../m14/runs/m15_merge_density/evaluation.json) · [Detector results](../m14/runs/m15_merge_density/observer_evaluation.json) · [Experiment plan](../_plans/m15_merge_density_repair_plan.md)
