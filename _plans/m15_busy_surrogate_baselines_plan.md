# Six surrogate baselines on the M15 three-lane freeway

Use the existing 2 km freeway with three through lanes, a 100 m acceleration lane, and a 120 km/h ramp. The user chose the busier-ramp variant. Use a single 1,800 veh/h meter, 500–850 veh/h base ramp demand with 350–750 veh/h surges capped at 1,400, and 750–1,250 veh/h for constant-ramp profiles. Retain M15 mainline ranges and LC2013 defaults. Advance the demand family version to 4 and freeze 18 development, 30 ID and 12 OOD profiles before training. Use the original three traffic seeds per ID/OOD profile.

Run the 404 initial characterization episodes and 288 mixed-controller episodes, and split them once for all methods. Use the same five bootstrap draws per member index across six arms. Compare DeepONet, time-aware GRU-direct, autoregressive MLP, compact spatial FNO, calibrated CTM and CTM with a learned discharge correction. Report the initial and final free-rollout prediction errors. The compact FNO and DeepONet differ in capacity. The CTM is an aggregate conservation model with total corridor capacity and lane-average detector output. It represents an effective bottleneck; SUMO generates lane-changing traffic. Calibrate six physical parameters per bootstrap member in the ordinary CTM and recalibrate on each new on-policy batch. Initialize each hybrid member from the corresponding validation-selected round-zero physical fit, keep those physics fixed, and fit a five-coefficient discharge correction. Use bounded train-only search with validation selection for both CTMs. Account for the shared initial physical fits in the hybrid compute total.

PPO uses 300,000 requested transitions per round, three validation checkpoints, 18 development episodes per checkpoint, up to five rounds, and the ACC stopping rule. Each model runs three policy seeds. All arms use the same reward scale, warm-up, and fixed profile files. Include pass-through and the single best E0 constant as conventional controls. The one-second SUMO evaluation TTS integrates all vehicles on the network, virtual ramp queue and pending mainline vehicles. The original queue already includes ramp vehicles pending insertion. Policy training and checkpoint selection use lane-corrected detector-based TTS reward with conservation backlog, as distinct from the directly measured final score. Always report the pilot metering result, including a missed target.

Pair final episodes on profile set, profile ID and traffic seed. Verify selected weights, charged budgets and complete pairs. Report policy-seed means, sample SD and paired uncertainty. The detector correction keeps lane 0 at ordinary stations and drops only the acceleration lane at the merge. The neural normalization scales are 6,000 for total mainline demand and exit flow and 2,000 for admitted ramp flow. Set the surrogate exit-flow ceiling to 9,000 veh/h, covering the observed interval rates.

## Reproducing the comparison

From the repository root, use the project virtual environment with the `m14[sumo,m15]` dependencies, or set `M15_PYTHON` to an equivalent interpreter. The driver prepares a new directory, freezes the profiles, generates and checks the 692 labels, runs the fixed controls and six learned-policy arms, and writes `results_verified.json`.

```sh
m14/experiments/m15_busy/run.sh m14/runs/m15_busy_replica
```

The same command with `--resume` continues an interrupted replica in its original directory. The [completed-results audit](../m14/experiments/m15_busy/audit.py) can also be invoked with `--run` and a run directory.
