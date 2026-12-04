# MLP, FNO and CTM on the ACC varied-profile benchmark

DeepONet had lower mean TTS than the MLP, the compact FNO and both CTMs on ID and OOD demand. Of the three new models, the MLP came closest. Its paired intervals against DeepONet included zero on both sets. GRU-direct had the lowest observed mean on both sets, and its intervals against DeepONet also included zero. The strongest evidence for a transfer advantage here is against the tested FNO and CTM configurations.

The hybrid CTM improved initial exit-flow and return prediction relative to the calibrated physical model, while their transferred policies had similar mean TTS. All 43 breakdowns recorded for hybrid CTM-PPO came from policy seed 0, illustrating the variation that the overall mean can conceal.

## Policy transfer to SUMO

The common test set contains 30 ID and 12 OOD demand profiles with three traffic seeds per profile. Each method has three independently trained PPO policies. The table reports mean total time spent in vehicle-hours and sample SD across policy seeds. Lower TTS is better.

| PPO training plant | ID TTS | OOD TTS | Charged SUMO episodes per seed | Accounted compute, h |
|---|---:|---:|---:|---:|
| DeepONet | 44.10 ± 2.61 | 49.82 ± 2.23 | 944 ± 31 | 6.77 ± 1.20 |
| GRU-direct | 42.80 ± 0.20 | 47.43 ± 0.61 | 908 ± 0 | 5.08 ± 0.07 |
| MLP | 45.15 ± 3.14 | 53.24 ± 3.36 | 944 ± 31 | 3.61 ± 0.19 |
| FNO | 65.37 ± 2.46 | 76.24 ± 7.16 | 908 ± 54 | 3.64 ± 0.12 |
| Calibrated CTM | 66.57 ± 2.02 | 87.68 ± 5.18 | 926 | 6.5 |
| Hybrid CTM | 67.01 ± 5.00 | 87.45 ± 6.50 | 854 ± 0 | 3.55 ± 0.16 |

DeepONet scores come from the local replay of the original ACC policies. The calibrated CTM scores come from the original frozen evaluation, including its extension accounting of 692 initial and 234 development episodes. Every new method is charged for 692 reused initial episodes and 54 development episodes per executed aggregation round. All final evaluation episodes are excluded. Compute sums process and episode times under differing hardware, concurrency and SUMO interfaces. The hybrid row includes the inherited 62.34-second physical calibration.

## Paired policy differences

The point estimate is the percentage reduction in mean TTS for the first method relative to the second. A positive value favors the first method. The study interval resamples policy seeds, then paired episodes within each seed. The sensitivity interval resamples policy seeds and shared profile identities, keeping each profile’s three traffic seeds together. Both use 5,000 draws and 95% percentile intervals.

| Comparison | ID reduction | ID study interval | ID profile interval | OOD reduction | OOD study interval | OOD profile interval |
|---|---:|---:|---:|---:|---:|---:|
| MLP vs DeepONet | -2.4% | -8.6 to +4.4% | -10.8 to +5.9% | -6.9% | -14.2 to +0.7% | -17.6 to +3.3% |
| FNO vs DeepONet | -48.2% | -59.0 to -36.6% | -65.0 to -32.0% | -53.0% | -76.6 to -35.9% | -79.4 to -29.6% |
| Hybrid CTM vs DeepONet | -52.0% | -73.2 to -37.1% | -79.0 to -33.2% | -75.5% | -90.4 to -62.6% | -97.6 to -52.2% |
| Calibrated CTM vs DeepONet | -51.0% | -59.8 to -42.6% | -66.6 to -36.3% | -76.0% | -92.8 to -60.2% | -100.4 to -50.3% |
| Hybrid CTM vs Calibrated CTM | -0.7% | -10.3 to +5.4% | -10.0 to +6.1% | +0.3% | -14.3 to +10.7% | -13.8 to +10.1% |
| GRU-direct vs DeepONet | +2.9% | -3.4 to +8.7% | -3.7 to +10.1% | +4.8% | -0.4 to +10.4% | -0.4 to +11.1% |
| MLP vs GRU-direct | -5.5% | -13.3 to +0.8% | -15.7 to +1.1% | -12.2% | -20.6 to -6.0% | -25.8 to -2.9% |
| FNO vs MLP | -44.8% | -60.4 to -30.3% | -67.3 to -24.0% | -43.2% | -62.1 to -26.6% | -68.8 to -18.3% |

## SUMO queues and breakdowns

Queue columns give means across held-out episodes and policy seeds. The maximum is computed within each episode before averaging. Breakdown counts aggregate all policy–episode pairs.

| PPO training plant | ID mean queue | ID max queue | ID breakdowns / 270 | OOD mean queue | OOD max queue | OOD breakdowns / 108 |
|---|---:|---:|---:|---:|---:|---:|
| DeepONet | 14.47 | 38.19 | 7 | 14.66 | 41.07 | 1 |
| GRU-direct | 13.70 | 35.48 | 0 | 12.78 | 38.50 | 0 |
| MLP | 15.91 | 41.36 | 0 | 18.18 | 50.25 | 0 |
| FNO | 28.76 | 73.30 | 1 | 27.79 | 69.79 | 0 |
| Calibrated CTM | 27.88 | 65.75 | 6 | 24.80 | 62.92 | 1 |
| Hybrid CTM | 26.95 | 63.00 | 30 | 25.73 | 66.77 | 13 |

## Held-out trajectory prediction

Each plant predicts the complete 120-interval trajectory using recorded boundary inputs. MLP and FNO feed back their own predictions after initialization on an empty road. The metrics average per-trajectory errors on the common 101 test trajectories. The final ensemble is the last fine-tuned ensemble in each seed. The calibrated CTM entry evaluates the initial physical model used to train all three selected CTM policies.

| Plant | Density relative L2, % | Exit-flow relative L2, % | Return relative error, % |
|---|---:|---:|---:|
| DeepONet | 18.18 | 4.99 | 4.71 |
| GRU-direct | 18.23 | 4.81 | 6.61 |
| MLP | 26.57 | 6.70 | 10.61 |
| FNO | 45.46 | 11.28 | 35.97 |
| Calibrated CTM | 42.02 | 11.94 | 21.26 |
| Hybrid CTM | 42.31 | 9.31 | 14.85 |

Before aggregation, held-out density / exit-flow / return errors were 26.55 / 6.52 / 9.21% for MLP, 44.80 / 11.64 / 42.31% for FNO and 41.96 / 9.78 / 15.88% for hybrid CTM. The original calibrated physical model gave 42.02 / 11.94 / 21.26%.

## Seed-level policy selection

| Method | Seed | Selected round | Rounds run | Charged episodes | ID TTS | OOD TTS |
|---|---:|---:|---:|---:|---:|---:|
| MLP | 0 | 4 | 5 | 962 | 44.15 | 50.53 |
| MLP | 1 | 2 | 4 | 908 | 48.66 | 57.00 |
| MLP | 2 | 5 | 5 | 962 | 42.63 | 52.19 |
| FNO | 0 | 3 | 3 | 854 | 63.95 | 71.57 |
| FNO | 1 | 5 | 5 | 962 | 63.95 | 72.67 |
| FNO | 2 | 3 | 4 | 908 | 68.21 | 84.48 |
| Hybrid CTM | 0 | 1 | 3 | 854 | 72.57 | 94.31 |
| Hybrid CTM | 1 | 1 | 3 | 854 | 65.62 | 86.65 |
| Hybrid CTM | 2 | 1 | 3 | 854 | 62.85 | 81.38 |

## Methods and verification

The MLP has 142,868 trainable parameters per member. The compact FNO has 3,878, the GRU-direct has 751,892 and DeepONet has 972,290. Each hybrid member fits five coefficients on top of the shared physical calibration. MLP and FNO trained by one-step teacher forcing and used validation errors from free-running trajectories for checkpoint selection. The hybrid fitted a bounded sigmoid discharge correction by derivative-free full-trajectory search. This study uses one architecture per family on one detector grid. Capacity, state representation, optimization and rollout error can all affect the comparison.

The original checkpoint manifests and the new audit agree on the fine-tuning inputs. Every member replayed its 486 round-zero bootstrap draws plus the latest round’s 54 development trajectories. Earlier rounds carried forward through weights. Model validation always used the same 105 trajectories. SUMO development chose each final policy. Every complete model has 270 ID and 108 OOD policy–episode pairs.

The first socket and in-process SUMO 1.27.1 comparison exactly matched TTS, return and all 21 numerical arrays on 54 development trajectories. A second replay exactly matched TTS, return, both queue metrics, vehicles served, breakdown, and mean action for all 378 archived DeepONet episodes. These 432 verification episodes are excluded from training cost. All 166 repository tests passed.

The archived protocol, numerical audit, raw model reports and policy scores are available below.

- [Experiment protocol](../_plans/m16_dynamics_acc_plan.md)
- [Independent checks, per-seed scores, and paired intervals](../m14/runs/dynamics_acc_20261126/results_verified.json)
- [MLP table and raw results](../m14/runs/dynamics_acc_20261126/runs/study/mlp/summary.md)
- [FNO table and raw results](../m14/runs/dynamics_acc_20261126/runs/study/fno/summary.md)
- [Hybrid CTM table and raw results](../m14/runs/dynamics_acc_20261126/runs/study/ctm_residual/summary.md)
- [Calibrated CTM trajectory replay](../m14/runs/dynamics_acc_20261126/runs/calibrated_ctm/round0/eval_test.json)
- [Original calibrated CTM policy audit](../runs/ctm_delivery/table2_audit/verified_table2.json)
