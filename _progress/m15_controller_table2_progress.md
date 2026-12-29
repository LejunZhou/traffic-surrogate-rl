# M15 controller comparison in microscopic SUMO

[One-page PDF](../output/pdf/m15_controller_table2.pdf) · [LaTeX table](../output/pdf/m15_controller_table2.tex)

| Method | ID TTS | ID mean queue | ID max queue | OOD TTS | OOD mean queue | OOD max queue | SUMO episodes | Compute (h) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Constant u = 0 | 517.55 | 447.50 | 884.10 | 507.02 | 432.05 | 837.42 | 0 | 0.00 |
| Constant u = 0.5 | 140.46 | 49.36 | 109.12 | 147.70 | 34.26 | 79.58 | 0 | 0.00 |
| Constant u = 0.8 | 116.50 | 15.31 | 46.56 | 135.96 | 12.28 | 33.42 | 132 | 0.05 |
| Constant u = 1 | 115.37 | 14.39 | 44.86 | 134.00 | 10.92 | 31.44 | 0 | 0.00 |
| Direct SUMO-PPO (matched) | 145.65 ± 34.65 | 66.70 ± 36.00 | 139.02 ± 63.88 | 151.64 ± 22.41 | 66.16 ± 25.66 | 130.73 ± 34.48 | 962 | 0.26 |
| Direct SUMO-PPO (standard) | 120.33 ± 13.32 | 40.27 ± 14.05 | 93.40 ± 26.06 | 134.51 ± 8.49 | 47.88 ± 11.43 | 108.63 ± 17.70 | 1,216 | 0.33 |
| Calibrated CTM-PPO | 115.92 ± 6.96 | 25.16 ± 3.80 | 65.91 ± 7.43 | 138.45 ± 9.17 | 33.16 ± 7.27 | 82.40 ± 17.38 | 962 | 0.87 |
| Hybrid CTM-PPO | 115.91 ± 2.95 | 19.41 ± 5.23 | 55.90 ± 9.59 | 140.10 ± 5.07 | 25.01 ± 20.86 | 63.77 ± 49.49 | 962 | 0.86 |
| MLP-PPO | 109.03 ± 10.09 | 23.01 ± 6.91 | 62.97 ± 14.53 | 137.72 ± 7.72 | 42.14 ± 5.06 | 104.69 ± 14.12 | 944 | 0.67 |
| Compact FNO-PPO | 109.02 ± 9.20 | 21.69 ± 3.18 | 61.07 ± 3.45 | 130.30 ± 5.62 | 32.43 ± 17.12 | 80.56 ± 37.04 | 962 | 0.84 |
| GRU-direct-PPO | 101.79 ± 0.51 | 21.51 ± 1.39 | 59.16 ± 0.53 | 123.46 ± 4.01 | 35.87 ± 2.82 | 92.74 ± 6.50 | 944 | 3.12 |
| DeepONet-PPO | 99.84 ± 0.54 | 19.20 ± 0.22 | 56.47 ± 1.38 | 119.06 ± 2.80 | 32.16 ± 1.99 | 86.77 ± 3.51 | 962 | 3.42 |
| Surrogate-MPC | 111.13 ± 1.89 | 19.19 ± 1.35 | 57.91 ± 3.34 | 135.06 ± 5.68 | 25.76 ± 1.77 | 72.39 ± 0.61 | 962 | 3.22 |

Each policy seed was evaluated on 30 in-distribution and 12 out-of-distribution profiles, each with three traffic seeds. Learned rows show mean ± sample SD across three policy seeds.

TTS is full-episode total time spent in vehicle-hours. Queues count ramp vehicles. Max queue is the mean of the one-second peak from each episode.

Costs are means per policy seed and exclude final testing. The 0.8 meter was selected in a 132-run sweep. The 944-episode mean corresponds to 962, 908 and 962 runs.

Surrogate costs include the shared 692 initial runs. Direct PPO hours sum simulator training and validation episode times and exclude gradient updates.

MPC uses the final DeepONet ensembles and a 10-minute horizon with known demand. Its cost covers inherited data and plant fitting. Online planning time is reported separately.

The congestion-augmented DeepONet was tested with a frozen policy. A PPO policy trained on that update, ALINEA and PI-ALINEA remain unevaluated here.

The prescribed closed and half-open meters were scored on 252 additional SUMO episodes. Direct PPO used 800 training plus 162 validation runs at the matched budget and 1,000 training plus 216 validation runs at the standard budget.

[Three-lane MPC evaluation and online timing](m15_mpc_progress.md) · [Raw aggregation by training seed](../m14/runs/m15_table2/table.json) · [Reproduction script](../m14/experiments/m15_busy/controller_table2.py) · [ACC manuscript table](../paper/root.tex#L759)
