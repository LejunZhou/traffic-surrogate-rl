# GRU-direct on the ACC varied-profile benchmark

The original Drive project exposes the 692 round-zero trajectory files and reference evaluation JSONLs. The retrieved files and integrity records are under `m14/runs/imports/acc_gru_20261125/`. The isolated study snapshot, command log, and outputs live under `m14/runs/gru_time_acc_20261125/`. The decoder receives interval-start time in addition to the GRU hidden state. Tests cover full, cached and batched time-aware inference, loading and fine-tuning checkpoints and equivalence of training targets and gradients. The paper checkout is separate.

Preflight passed. All 692 trajectories matched the archived CTM fork on split, traffic seed, profile, controller class, return and breakdown indicator. The dataset metadata SHA-256 matched the archived paper request. All scenario and evaluation configurations checked against the original snapshot were byte-identical. The original SUMO evaluation JSONLs reproduced the published ID/OOD mean TTS for DeepONet-PPO, direct SUMO-PPO and PI-ALINEA. The isolated 160-test suite passed. Five 300-epoch round-zero fits launched on the local CPU. The driver queues seeds 0–2, up to five aggregation rounds each, followed by frozen SUMO evaluation.

For a same-host comparison, the selected DeepONet-trained PPO checkpoint from each seed was recovered and matched by SHA-256 to the archived SUMO evaluation request. The same three policies were replayed on this Mac on all 378 frozen episodes. Scenario, reward, evaluator, network builder and rollout source match the archived study. This is an additional evaluation cost and is excluded from training cost.

## Completed three-seed comparison

All three GRU-direct policies trained for four aggregation rounds. SUMO validation selected rounds 4, 3 and 3 for seeds 0, 1 and 2. Every run used 692 shared initial trajectories and 216 validation trajectories, totaling 908 charged simulator episodes. There were 378 final SUMO episodes for GRU-direct and a further 378 for replay of the original DeepONet-trained policies. Both final evaluations are excluded from training cost.

| Controller | ID TTS (vehicle-hours) | OOD TTS (vehicle-hours) | SUMO episodes per seed |
|---|---:|---:|---:|
| GRU-direct-PPO | 42.80 ± 0.20 | 47.43 ± 0.61 | 908 |
| DeepONet-PPO | 44.10 ± 2.61 | 49.82 ± 2.23 | 944 ± 31 |
| Direct SUMO-PPO | 53.47 ± 10.92 | 60.64 ± 15.46 | 1469 ± 2 |
| PI-ALINEA | 47.34 | 53.19 | 882 |

Relative to the same-host DeepONet replay, GRU-direct reduced mean TTS by 2.93% on ID demand (paired hierarchical-bootstrap 95% interval −3.43% to +8.73%) and by 4.81% on OOD demand (−0.37% to +10.36%). Relative to the archived PI-ALINEA baseline, GRU-direct reduced TTS by 9.6% ID and 10.8% OOD. No evaluation episode for GRU-direct crossed the study's sustained-breakdown threshold. The paired analysis used every frozen profile and traffic seed, with no duplicate or missing episodes.

On the 101 held-out surrogate test trajectories, the final ensembles had density relative L2 errors of 18.23% for GRU-direct and 18.18% for DeepONet. Corresponding exit-flow errors were 4.81% and 4.99%, and return reconstruction errors were 6.61% and 4.71%. The GRU-direct ensembles missed 5–6 of 47 recorded breakdowns across the three final ensembles. The OOD policy evaluation shifts demand on this one detector grid. With three policy seeds the data allow an advantage in either direction. GRU-direct uses 751,892 parameters per member and DeepONet uses 972,290.

Summed accounted compute was 5.08 ± 0.07 hours for GRU-direct, including 3.21 hours attributed to reuse of the original Colab data-generation work. The new computation ran locally on an Apple M5. The archived DeepONet runs used Colab and two inference implementations. These times combine different hardware and execution conditions.

The frozen experiment, inputs, and primary outputs are available here.

- [Full result tables and per-seed comparisons](../m14/runs/gru_time_acc_20261125/runs/study/gru_direct/summary.md)
- [Verified episode pairs, selected policies and same-host intervals](../m14/runs/gru_time_acc_20261125/results_verified.json)
- [Paper-format LaTeX row](../m14/runs/gru_time_acc_20261125/runs/study/gru_direct/table2_row.tex)
- [Reproduction command](../m14/runs/gru_time_acc_20261125/run.sh) and [original-input verification](../m14/runs/gru_time_acc_20261125/inputs_verified.json)

The raw files and checkpoints are in the local ignored run directories. This progress record contains the numerical results independently of those directories.
