# Expanded one-lane ACC controller comparison

[One-page PDF](../output/pdf/one_lane_controller_table2.pdf) · [LaTeX table](../output/pdf/one_lane_controller_table2.tex)

| Method | ID TTS | ID mean queue | ID max queue | OOD TTS | OOD mean queue | OOD max queue | SUMO episodes | Compute (h) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Constant u = 0 | 259.21 | 232.05 | 456.50 | 262.35 | 229.66 | 435.08 | 0 | 0.0 |
| Constant u = 0.4 (tuned) | 74.27 | 27.27 | 57.57 | 98.40 | 20.52 | 51.00 | 396 | 2.1 |
| Constant u = 0.5 | 77.09 | 10.50 | 25.70 | 92.12 | 5.94 | 26.33 | 0 | 0.0 |
| Constant u = 1 | 82.09 | 0.13 | 1.00 | 93.36 | 0.12 | 1.00 | 0 | 0.0 |
| ALINEA | 51.39 | 20.74 | 54.67 | 56.49 | 18.43 | 54.22 | 666 | 3.8 |
| PI-ALINEA | 47.34 | 18.02 | 47.20 | 53.19 | 18.15 | 52.64 | 882 | 4.9 |
| Direct SUMO-PPO (1,000) | 58.19 ± 10.22 | 26.23 ± 7.70 | 60.97 ± 17.10 | 69.36 ± 15.42 | 23.69 ± 6.57 | 62.20 ± 13.02 | 1,215 | 5.4 |
| Direct SUMO-PPO (1,200) | 53.47 ± 10.92 | 21.84 ± 6.26 | 53.59 ± 17.29 | 60.64 ± 15.46 | 19.37 ± 4.14 | 54.26 ± 8.46 | 1,469 | 6.6 |
| Calibrated CTM-PPO | 66.57 ± 2.02 | 27.88 ± 1.38 | 65.75 ± 2.48 | 87.68 ± 5.18 | 24.80 ± 0.99 | 62.92 ± 1.56 | 926 | 6.5 |
| DeepONet-PPO, no aggregation | 53.33 ± 2.93 | 24.58 ± 2.86 | 53.61 ± 4.31 | 55.86 ± 1.49 | 21.36 ± 1.72 | 56.52 ± 2.30 | 692 | 4.2 |
| DeepONet-PPO | 44.10 ± 2.61 | 14.47 ± 2.02 | 38.19 ± 6.32 | 49.82 ± 2.23 | 14.66 ± 1.46 | 41.07 ± 1.89 | 944 | 5.9* |
| MLP-PPO | 45.15 ± 3.14 | 15.91 ± 3.08 | 41.36 ± 5.04 | 53.24 ± 3.36 | 18.18 ± 3.10 | 50.25 ± 7.77 | 944 | 3.6 |
| Compact FNO-PPO | 65.37 ± 2.46 | 28.76 ± 2.12 | 73.30 ± 5.84 | 76.24 ± 7.16 | 27.79 ± 2.51 | 69.79 ± 6.14 | 908 | 3.6 |
| Hybrid CTM-PPO | 67.01 ± 5.00 | 26.95 ± 4.43 | 63.00 ± 12.51 | 87.45 ± 6.50 | 25.73 ± 8.32 | 66.77 ± 18.24 | 854 | 3.5 |
| GRU-direct-PPO | 42.80 ± 0.20 | 13.70 ± 0.16 | 35.48 ± 0.23 | 47.43 ± 0.61 | 12.78 ± 0.53 | 38.50 ± 0.46 | 908 | 5.1 |
| Surrogate-MPC (submitted) | 86.48 ± 0.68 | 1.79 ± 0.26 | 14.08 ± 0.59 | 91.43 ± 2.05 | 2.46 ± 0.14 | 20.47 ± 0.21 | 944 | 5.6 |
| Full-horizon MPC, free actions | 70.92 ± 6.25 | 11.90 ± 0.26 | 35.74 ± 0.96 | 78.38 ± 9.74 | 14.15 ± 1.10 | 46.32 ± 2.28 | 944† | 5.6† |
| Full-horizon MPC, six blocks | 47.03 ± 0.32 | 13.23 ± 0.03 | 34.14 ± 0.10 | 54.88 ± 0.45 | 16.33 ± 0.65 | 47.94 ± 1.22 | 944† | 5.6† |


TTS is total time spent in vehicle-hours. Ramp queues are in vehicles. Max queue is the mean of the peak queue in each episode, using one-second samples.

Each trained method uses three policy or ensemble seeds, each scored on 90 ID and 36 OOD episodes. Entries show the mean ± sample SD across the three seed means.

SUMO episodes and summed compute hours are per-seed means and exclude final tests. Direct-PPO labels give training episodes before validation. Compute spans different hardware.

* The submitted table gives DeepONet-PPO 5.9 h. The archived run ledger gives 6.77 h. Calibrated CTM uses the submitted extension accounting.

† The later MPC variants reuse the submitted ensembles. These costs cover the inherited models only. Additional planner-development cost was not separately totaled. Online solves averaged 1.09 s per action.

GRU-direct had the lowest observed mean TTS. The 95% paired bootstrap intervals for its TTS reduction relative to DeepONet included zero on both test sets. The four added surrogate baselines were reevaluated from their saved profile/seed-matched records. The tuned constant and no-aggregation ablation were recovered from the original evaluation archive. The full-horizon MPC comparisons use all 756 validated episodes.

[Submitted Table II](../paper/root.tex#L759) · [Surrogate baseline study](m16_dynamics_acc_progress.md) · [Three-seed MPC table](../m14/runs/study/mpc_three_seed_20260925/table2.md) · [Full-horizon MPC evaluation](../m14/runs/imports/colab_mpc_20261009/mpc_projected_adam_colab_v6e_20261009/summary.md) · [Archived rows and generator](../m14/runs/one_lane_table2/)
