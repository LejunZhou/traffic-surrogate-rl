# M16 plan: learned-surrogate baselines for the M14 paper (drafted 2026-10-02)

## Why
Table II compares the DeepONet surrogate with one physics model (calibrated CTM). That supports
"a learned surrogate beats a calibrated CTM", but not "a neural operator is the right surrogate".
On a 19-station corridor, resolution invariance buys nothing, so a reviewer will ask whether any
good sequence model does as well. More surrogates also add points to the paper's
accuracy ↔ transferred-TTS relationship (Theorem 1).

## Baselines (priority order)
1. **GRU-direct** (this milestone, first): the same causal GRU branch with an MLP read-out straight to the
   19 densities + exit flow; no trunk, no time input. Isolates the operator structure.
2. Autoregressive one-step MLP ensemble (MBPO-style): (ρ_k, d_k, q^r_k) → (ρ_{k+1}, q^out_k).
3. Autoregressive 1-D FNO over space (Markov neural operator), boundary inputs as channels.
4. CTM + learned residual (hybrid), on top of the existing calibrated CTM.
Tier 2: Koopman/DMDc, calibrated METANET; DeepONet ablations (MLP branch, round-0 only, single vs ensemble).

## Protocol (identical for every surrogate)
- Reuse the finished study's round-0 store (`m14_ramp60/data/round0`, 692 trajectories, same split).
- Same loss, normalisation, 5 bootstrap members, optimiser and epochs; same aggregation loop
  (5 × 300k PPO steps, top-3 SUMO validation, stop Δ < 2 for 2 rounds), PPO settings, seeds 0–2.
- Same frozen ID (30 × 3) / OOD (12 × 3) SUMO evaluation; paired reductions on identical episodes.
- Report Table I metrics (round-0 and final ensembles) and a Table II row with SUMO episodes and compute.

## GRU-direct implementation
- `m14/src/surrogate/deeponet.py`: `PlantGRUDirect` (+ `GRUDirectBranch`), built by `build_plant_model` for
  `branch.type: gru_direct`. It exposes PlantDeepONet's interface (one-hot node selectors in place of trunk
  features), so the trainer, `DeepONetEnsemble`, the GRU cache, `SurrogateVecEnv`, Surrogate-MPC and the
  aggregation loop are unchanged.
- `m14/configs/gru_direct.yaml`: head 3 × 512 GELU, mirroring the trunk (0.75 M vs 0.97 M parameters).
- `m14/scripts/run_gru_direct_baseline.py`: stages train / ppo / evaluate / report / smoke.
- `colab/m14_gru_direct.ipynb` + bundle (`scripts/build_ctm_colab_bundle.py --notebook ...`).

## Open decisions
- Whether GRU-direct goes in the paper's Table II or in an ablation paragraph (depends on the result).
- Which of baselines 2–4 to run next.
