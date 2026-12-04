# Plan: diagnose the Surrogate-MPC baseline (M14, 60 km/h study)

Date: 2026-10-04. Progress: `_progress/m14_mpc_diagnosis_progress.md`.

## Question
Table II of the paper reports Surrogate-MPC at TTS 86.5 (ID) / 91.4 (OOD) veh h, worse than constant
u = 1 (82.1 / 93.4) and twice Surrogate-PPO (44.1 / 49.8), although both use the same final aggregation
ensemble. Why, and should the MPC be improved before it stays in the paper?

## Steps
1. Read `m14/src/rl/surrogate_mpc.py` against `paper/mpc_formulation.tex` and the Table II protocol
   (`m14/runs/study/mpc_three_seed_20260925`), and re-read the earlier diagnostics in that study's
   `diagnostics/analysis.md` (logit saturation, outflow optimism, TTS decomposition).
2. Experiment 1 (surrogate only): open-loop episode TTS predicted by the ensemble-mean DeepONet for
   constant u on heavy test profiles versus SUMO for the same constants (does the model know u = 1 is bad?).
3. Experiment 2 (surrogate only): the MPC's own horizon objective evaluated at saved closed-loop states for
   H = 10 ... 120 steps (is a 10-minute horizon enough to see the breakdown cost?).
4. Experiment 3 (closed loop in SUMO, seed 100, profiles 26, 3, 9, 0, 18): same plant and objective with a
   non-saturating solver (bounded multi-start Adam, derivative-free CEM, piecewise-constant CEM) at
   H = 20, 40, 60, 120.
5. Write the diagnosis and a recommendation for the paper (keep / caveat / fix and rerun the MPC row).

## Artifacts
- `m14/scripts/mpc_diag/diag_mpc.py` (batched-candidate MPC variants, same cost as the original; parity-checked),
  `run_variant.py` (closed-loop SUMO runner), `probe.py`, `probe_horizon.py`.
- Results JSON in `_progress/m14_mpc_diagnosis.json`; raw episodes in the session scratchpad (not kept).
- SUMO episodes of this diagnosis are logged under ledger study `mpc_diag_20261004` (evaluation only, never a training cost).
