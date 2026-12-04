# Six-block MPC analysis progress

Started from the verified 756-episode cloud export. Reviewing frozen solver and
saved traces; no simulations or training launched. The optimization uses four
starting plans and the same one-second soft budget for both parameterizations.

## Completed analysis — 2026-10-09

Source: `m14/runs/imports/colab_mpc_20261009/mpc_projected_adam_colab_v6e_20261009`.
Only the verified cloud run was analyzed, with fingerprint
`306d7eb27e007fc2dc4ed0ea7c02fc5a2690e13ecdf7cd66403630a3be744d42`.
The interrupted Mac run was not included. No paper changes or new experiments.

Reproduction: `.venv-traffic-rl/bin/python m14/scripts/mpc_diag/analyze_block_gap.py`.
Outputs: `_progress/figures/mpc_blocks_analysis_20261009/analysis.json`,
`diagnosis.png`, and `diagnosis.pdf`.

### Findings

| Metric | ID free | ID six blocks | OOD free | OOD six blocks |
|---|---:|---:|---:|---:|
| TTS (veh h) | 70.921 | 47.029 | 78.377 | 54.876 |
| Mainline component | 40.341 | 31.348 | 45.072 | 32.827 |
| Ramp queue component | 11.974 | 13.290 | 14.128 | 16.338 |
| Upstream queue component | 18.606 | 2.390 | 19.177 | 5.711 |
| Mean requested action | 0.584 | 0.589 | 0.536 | 0.549 |
| Action total variation | 15.104 | 4.633 | 15.019 | 4.452 |
| Fraction of action changes exceeding 0.2 | 18.39% | 4.62% | 17.94% | 4.75% |
| One-step outflow prediction bias (veh/h) | +112.415 | +29.030 | +116.429 | +36.499 |
| One-step outflow MAE (veh/h) | 170.125 | 84.009 | 188.131 | 95.442 |
| Episodes with breakdown flag | 44.81% | 17.78% | 70.37% | 35.19% |
| Mean Adam iterations per solve | 17.065 | 17.059 | 16.866 | 16.824 |
| Mean solve time (s) | 1.0884 | 1.0886 | 1.0915 | 1.0910 |
| First-decision predicted cost (veh h) | 51.234 | 55.700 | 57.303 | 60.411 |

The six-block restriction produces much smoother applied control with a similar
average metering action. Lower TTS comes from reduced mainline and upstream
occupancy, despite a small increase in ramp waiting. The saved breakdown flag
means density above 60 veh/km for at least ten consecutive 30-second steps.

Prediction optimism is substantially greater along free-action trajectories.
At the first decision, the state and initial candidate costs match exactly
between methods. Free actions achieve a lower surrogate cost in 84.8% of ID and
70.4% of OOD pairs (remaining OOD comparisons include ties). Thus the evidence
does not support a simple explanation that free actions merely fail to minimize
the surrogate objective. It is consistent with freedom to exploit model error,
while the block restriction discourages rapidly varying plans.

Both methods receive nearly identical iteration counts. Only about four updates
are available near the start, when the remaining horizon is longest. Fewer
decision variables may still improve conditioning and search reliability; equal
iteration counts do not establish equal convergence. A budget ablation would
be needed to quantify this contribution.

Six blocks win 217/270 matched ID episodes and 87/108 OOD episodes. After
averaging matched ensemble/SUMO seeds within each demand profile, they win
27/30 ID profiles and 12/12 OOD profiles. Median paired TTS gains are only
1.986 ID and 6.565 OOD veh h, compared with mean gains of 23.893 and 23.501:
avoidance of particularly bad congested episodes contributes heavily to the mean.

### Interpretation and limits

At the initial 120-step horizon, free actions use 120 variables and six blocks
use six. Both optimize to the episode end with zero terminal cost. Blocks are
recomputed as the horizon shrinks; only the first action is applied, followed by
replanning every 30 seconds. They do not force the implemented controller to
hold one action for ten minutes.

For a fixed state and exact minimization of the same surrogate objective,
the free-action feasible set contains every six-block plan, so its optimal
predicted cost cannot be higher. This ordering need not hold for actual SUMO
TTS under approximate, repeated optimization with model error.

These are trajectory-level associations, not a causal decomposition: the
controllers visit different traffic states. Larger prediction errors can both
cause and result from congestion. Later optimized costs cannot be treated as
matched-state comparisons. Saved-plan revision magnitudes are not smaller for
six blocks, so we do not claim that less replanning explains the result.

A useful follow-up, not launched, would compare both parameterizations on fixed
development states at multiple solve budgets, initialize free actions from the
six-block plan, and evaluate their resulting actions/plans in SUMO. A controlled
smoothness-penalty comparison would help separate smoothing from dimensionality.
Do not tune these choices on the completed test set.

### Validation

The diagnostic script completed successfully for all 756 episodes and 378 pairs.
It checks 120 ordered control steps, remaining plan lengths, trace/requested-action
agreement, and identical initial states and initial costs for paired episodes.
It reconstructs every episode's reported TTS from road occupancy, ramp queue,
and pending mainline occupancy within 1e-4 veh h. These components use the saved
30-second TTS grid, not the separate one-second queue summary statistics.
The generated figure was visually inspected. Solver files `comparison_mpc.py`
and `diag_mpc.py` match the frozen source snapshot byte for byte.
