# M16 progress: learned-surrogate baselines

## 2026-10-02: GRU-direct implemented and ready for Colab
- Model: `PlantGRUDirect` in `m14/src/surrogate/deeponet.py`, selected by `branch.type: gru_direct`.
  Existing DeepONet checkpoints are unaffected (GRUBranch untouched; `build_plant_model` and
  `load_plant_checkpoint` now pass the geometry so GRU-direct knows the detector grid).
- Parameters: DeepONet 972,290; GRU-direct 751,380 (the same 149,760-parameter GRU in both).
- Driver: `m14/scripts/run_gru_direct_baseline.py`. Outputs `runs/gru_direct/round0`,
  `runs/aggregation/gru_direct_s<seed>/`, `runs/study/gru_direct/{eval,summary.md,summary.json,table2_row.tex}`.
  `--reference <finished study>` adds the DeepONet Surrogate-PPO, SUMO-PPO and PI-ALINEA rows for the same seeds
  (same metric code) and paired TTS reductions with hierarchical-bootstrap CIs. The DeepONet loop is charged
  with the same accounting (round-0 ledgers + member training + PPO + SUMO validation).
- Tests: `m14/tests/test_gru_direct.py` (6 tests: parameter budget, causality / node read-out, off-grid
  rejection, cached vs full ensemble stepping, train → checkpoint → fine-tune, surrogate env). Full m14 suite: 130 passed.
- Local smoke (`--stage smoke`, generated 18-rollout store, 1 round × 240 steps, 1 profile per set) passed end to end:
  train → aggregation round (SUMO validation, fine-tune) → ID/OOD evaluation → report. The report's
  `--reference` path was also checked against a fake arms.json (including the remapping of absolute Drive paths).
- Colab: `colab/m14_gru_direct.ipynb`; bundle `runs/gru_direct_delivery/m14_gru_direct_colab.zip` (100 files).
  It reads `MyDrive/m14_ramp60/data/round0` (read only) and writes `MyDrive/m14_gru_direct`.

## Next
- Run the notebook (seeds 0–2), then add the result row and decide on Table II vs an ablation paragraph.
- Then baselines 2–4 of the plan.

## 2026-11-26 completed GRU-direct experiment

The clock-matched GRU-direct comparison completed on the varied-profile ACC benchmark for seeds 0–2. The [experiment record](m16_gru_direct_acc_run_progress.md) gives the protocol, measured results, confidence intervals and saved runs.
