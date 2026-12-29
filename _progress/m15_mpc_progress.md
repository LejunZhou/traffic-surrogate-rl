# Three-lane surrogate MPC evaluation in SUMO

The 378 held-out MPC episodes completed in 44.3 minutes with eight local workers. DeepONet-PPO achieved lower mean total time spent on both sets. MPC used a more open meter and had a shorter mean ramp queue on OOD demand. It also experienced more sustained mainline breakdowns on both sets.

| Controller | ID TTS (veh h) | ID mean queue | ID max queue | OOD TTS (veh h) | OOD mean queue | OOD max queue |
|---|---:|---:|---:|---:|---:|---:|
| DeepONet-PPO | 99.84 ± 0.54 | 19.20 ± 0.22 | 56.47 ± 1.38 | 119.06 ± 2.80 | 32.16 ± 1.99 | 86.77 ± 3.51 |
| Surrogate-MPC | 111.13 ± 1.89 | 19.19 ± 1.35 | 57.91 ± 3.34 | 135.06 ± 5.68 | 25.76 ± 1.77 | 72.39 ± 0.61 |

Each entry with uncertainty is the mean ± sample standard deviation of the three seed means. Mean queue and max queue are episode averages in vehicles. On matched episodes, the percentage TTS reduction of PPO relative to MPC was 10.16% on ID (95% interval 5.04% to 14.42%) and 11.85% on OOD (5.49% to 17.74%). The percentile intervals use 10,000 draws, jointly resampling training seeds and demand profiles while keeping each profile's three traffic seeds and both controllers together.

| Ensemble seed | ID MPC TTS | OOD MPC TTS |
|---|---:|---:|
| 0 | 109.12 | 129.16 |
| 1 | 111.40 | 140.50 |
| 2 | 112.88 | 135.51 |

MPC had 94 sustained breakdowns in 270 ID episodes and 56 in 108 OOD episodes. Corresponding DeepONet-PPO counts were 4 and 11. The trigger is a maximum detector density above 30 veh/km/lane for at least ten consecutive half-minute intervals. The average metering action for MPC was 0.748 ID and 0.713 OOD, compared with 0.635 and 0.593 for PPO. These measures describe controller behavior under the same traffic. The tested variant is the original 10-minute ACC formulation. The one-lane study's later full-horizon, six-block formulation has no three-lane score in this experiment.

Online planning averaged 0.451 s per decision, with a 95th percentile of 0.568 s and a maximum of 1.905 s under eight-worker evaluation. All 45,360 solves finished within the 30 s control interval. No MPC evaluation recorded a SUMO teleport. Each ensemble inherited 962 training and development SUMO runs (692 initial and 270 development). The corresponding summed model/data compute averaged 3.22 h per ensemble, with no new training. Online timing and the 378 test runs are separate from this inherited cost.

[Full controller table (PDF)](../output/pdf/m15_controller_table2.pdf) · [Verified scores, intervals and timings](../m14/runs/m15_mpc/summary.json)

## Evaluation and reproduction

The evaluation uses the submitted ACC Table II receding-horizon controller on the M15 busier-ramp network. It applies the first action from a 20-interval plan, reoptimizes every 30 seconds with 30 warm-started Adam updates, and knows both future demand profiles. It uses terminal weight 0.5, density-offset feedback, and the round-5 five-member DeepONet ensemble for each training seed. The three-lane conversion from per-lane detector density to mainline inventory is part of the optimizer. The frozen SUMO evaluator measures full-system TTS every second. Its ramp queue mean and peak also use one-second samples.

The locked evaluation manifest contains the 270 ID and 108 OOD episodes from M15 Table II. Every PPO comparator has the same profile and traffic seed as its MPC counterpart. Each completed episode is written atomically with 120 decision timings and a checksum of its full trajectory. Validation on twelve planner states matched the archived Adam solution and density offset with independent lane scaling for one and three lanes.

[Evaluation protocol](../_plans/m15_mpc_plan.md) · [Frozen inputs, raw trajectories and status](../m14/runs/m15_mpc/) · [Evaluation driver](../m14/experiments/m15_busy/evaluate_mpc.py) · [Result audit](../m14/experiments/m15_busy/summarize_mpc.py)
