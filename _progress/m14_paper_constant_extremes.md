# M14 paper: constant-meter references and supported table entries

Evaluated on 2026-09-16 using the current M14 v3b scenario and frozen family-v2 profiles.

## Constant-controller results

| Controller | Set | Episodes | TTS (veh h) | Mean queue (veh) | Mean episode peak queue (veh) | Completed trips |
|---|---|---:|---:|---:|---:|---:|
| u=0 | ID | 90 | 259.21 | 232.05 | 456.50 | 1542.9 |
| u=0 | OOD | 36 | 262.35 | 229.66 | 435.08 | 1573.3 |
| u=1 | ID | 90 | 76.96 | 0.13 | 1.00 | 1852.0 |
| u=1 | OOD | 36 | 88.24 | 0.12 | 1.00 | 1885.8 |

All traffic entries are means over complete one-hour episodes: 30 ID profiles or 12 OOD profiles, each with seeds 100, 101, and 102. The two prescribed constant references require zero training/tuning episodes and zero training wall-clock hours. Their 252 final-test simulations are excluded from training cost.

## Metric definitions and checks

- TTS is the existing full-hour `episode_metrics` estimator: 30-second samples of density-derived mainline vehicle count plus interval-end virtual ramp queue and pending mainline vehicles, integrated in vehicle-hours. It is not negative reward return or an exact all-vehicle time integral.
- Queue mean and peak are computed from one-second virtual-queue samples (including released-but-not-inserted ramp vehicles). The maximum-queue column averages each episode peak, not the maximum over the entire test set.
- Completed trips are SUMO network arrivals, counted at one-second simulation steps and summed over the hour.
- Every expected (policy, profile, seed) combination was present exactly once; all 252 saved trajectories were loaded for verification. Actions were exactly the requested fixed value, with no storage override. Each density array had shape 19 by 120. TTS and completed trips were independently reconstructed from saved arrays.
- For u=0, ramp inflow was zero and the virtual queue never decreased. All episodes had zero teleports and zero discarded mainline vehicles.

## Existing M14 training-cost entries

| Paper row | SUMO episodes | Source and attribution |
|---|---:|---|
| Constant u=0.5 | 198 | `_progress/m14_alinea_tuning_v3b.json`: 11 fixed rates (0,0.1,...,1) times 18 validation episodes; selected rate u=0.5. |
| PI-ALINEA | 324 | Same artifact: 36 candidates times 6 screening episodes plus 6 candidates times 18 validation episodes. Entire joint ALINEA/PI search; excludes the independent constant sweep. |
| SUMO-PPO | 855 | `_progress/m14_scenario_v3_progress.md`: 700-episode training-budget arm, including its validation usage. |
| Surrogate-PPO | 962 | Same progress document: selected Round 5, 692 initial data episodes plus 5 rounds times 54 validation/aggregation episodes. |

The historical PI-ALINEA ledger total 522 combines 324 controller-search and 198 constant-search episodes. Assigning 324 and 198 separately avoids charging the independent constant sweep to PI-ALINEA. Standalone ALINEA cost remains blank because its independent selection/accounting has not been fixed.

Other ID/OOD traffic cells remain blank: the M14 progress document reports returns, while the local tuning JSON contains validation-only traffic statistics. Neither can substitute for held-out TTS, queue statistics, or completed trips. Historical training wall-clock cells remain blank because partial-stage durations and summed parallel episode runtimes do not establish total elapsed training time. The DeepONet table remains blank for the final Round-5 model; reported Round-0/Round-3 accuracy cannot be relabeled as Round 5.

## Reproduction and provenance

```sh
PATH="$PWD/.venv-traffic-rl/bin:$PATH" .venv-traffic-rl/bin/python scripts/eval_paper_constant_extremes.py --workers 8
```

- Runtime: Eclipse SUMO sumo 1.27.1 on the local Mac. The historical Windows SUMO version has not been verified; exact cross-machine reproduction is not established.
- Scenario: 10-degree ramp entry, discharge capacity 1200 veh/h, no queue storage cap, through-lane merge detector density.
- Provenance and input hashes: `runs/eval/m14_paper_constant_extremes/provenance.json`.
- Raw trajectories: `runs/eval/m14_paper_constant_extremes/rollouts/{test,ood}/`.
- Episode metrics: `runs/eval/m14_paper_constant_extremes/constants_{test,ood}.jsonl`.
- Full-precision means: `_progress/m14_paper_constant_extremes.json`.
- Evaluation ledger: `runs/ledger/m14_paper_constant_extremes.jsonl`; purposes `eval_test` and `eval_ood`, excluded from training cost.
- Code change: `rollout_episode` now retains the terminal `episode_queue_mean` and `episode_queue_max` alongside the existing control-step `max_queue`; four regression cases passed.

- test evaluation elapsed time: 327.1 s with 8 workers; this is evaluation time, not training cost.
- ood evaluation elapsed time: 128.6 s with 8 workers; this is evaluation time, not training cost.
