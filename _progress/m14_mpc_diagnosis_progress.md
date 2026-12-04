# Progress: Surrogate-MPC diagnosis (M14, 60 km/h study)

Plan: `_plans/m14_mpc_diagnosis_plan.md`. Date: 2026-10-04. All SUMO runs below are on the Mac
(SUMO 1.27.1, torch 2.13), seed-0 final ensemble `m14_s0/ensemble_r5` (the Table II MPC ensemble), SUMO seed 100,
ledger study `mpc_diag_20261004` (evaluation only). Scripts: `m14/scripts/mpc_diag/`.

## 1. What the paper reports and what the controller is
- Table II: Surrogate-MPC TTS 86.48 ± 0.68 (ID) / 91.43 ± 2.05 (OOD) veh h, mean queue 1.8 / 2.5, max queue 14 / 20;
  constant u = 1 gives 82.09 / 93.36, Surrogate-PPO 44.10 / 49.82, PI-ALINEA 47.34 / 53.19. The text (Sec. Experiments,
  "Surrogate-PPO") attributes the result to surrogate predictions being "insufficiently reliable for online MPC planning".
- Implementation (`m14/src/rl/surrogate_mpc.py`, matches `paper/mpc_formulation.tex`): horizon H = 20 steps (10 min),
  30 Adam steps at lr 0.1 on unbounded sigmoid logits warm-started from the shifted previous solution, ensemble-mean
  plant, TTS objective sum_h (N_h + Q_{h+1} + B_{h+1}) dt with B by conservation, terminal 0.5 (Q_H + B_H) dt (= 15 s per
  waiting vehicle), perfect demand forecast, additive density offset decayed by 0.9^h. No SUMO tuning of any MPC
  setting (ALINEA/PI-ALINEA were tuned with 666 / 882 episodes).
- Per-profile (seed-0 ensemble, test set): the MPC is fine on light profiles (TTS 22–30, same as every controller) and
  fails on the heavy ones, where it applies mean u 0.77–0.90: profile 3 TTS 270, 7: 124, 9: 339, 22: 162, 26: 384
  (PI-ALINEA on 26: 160, constant u = 1: 306). Mean upstream backlog (vehicles held outside the mainline entrance)
  is 46–48 % of its TTS (earlier diagnostics, `m14/runs/study/mpc_three_seed_20260925/diagnostics/analysis.md`).

## 2. Earlier diagnostics (2026-09-25, same study directory) — confirmed
- Logit saturation: replaying the saved episodes reproduces every action; |z| reaches 17–18, the gradient is < 1e-8
  in ~80 of 120 decisions, so once the warm start has pushed u to 1 the solver never leaves it. Example: profile 26,
  from k = 45 to the end the MPC holds u = 1.00 with 85–115 veh/km on the mainline and 130 → 690 vehicles pending
  upstream, while the same objective from zero logits chooses u ≈ 0.07–0.13 with a lower predicted cost.
- Running cost identity: N + Q + max(O − S − N − Q, 0) = max(N + Q, O − S); with a positive backlog estimate (always
  the case in the replays) the cost is O − S, so the density offset cancels and only the predicted exit flow carries a
  gradient. There is no exit-flow correction and no assimilation of the measured density into the GRU state.

## 3. Experiment 1 — does the plant know that u = 1 is bad? Yes.
Open-loop episode TTS (veh h) predicted by the ensemble-mean DeepONet for constant u (same cost code as the MPC with
H = K, parity-checked against the original solver to 1e-5) versus SUMO, seed 100:

| profile | u = 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.8 | 1.0 | PI-ALINEA |
|---|---|---|---|---|---|---|---|---|
| 0 SUMO / plant | 125 / 129 | 65 / 70 | 44 / 46 | 46 / 46 | 46 / 46 | 42 / 46 | 43 / 46 | 33 |
| 3 SUMO / plant | 183 / 187 | 124 / 129 | 75 / 173 | 297 / 326 | 289 / 319 | 290 / 314 | 306 / 314 | 121 |
| 9 SUMO / plant | 302 / 308 | 243 / 248 | 249 / 270 | 272 / 307 | 265 / 296 | 252 / 302 | 251 / 302 | 140 |
| 18 SUMO / plant | 72 / 74 | 27 / 30 | 22 / 25 | 22 / 25 | 22 / 25 | 22 / 25 | 22 / 25 | 22 |
| 26 SUMO / plant | 283 / 289 | 223 / 233 | 218 / 239 | 210 / 235 | 200 / 296 | 339 / 369 | 306 / 369 | 160 |

The plant reproduces the SUMO landscape to within a few veh h away from the breakdown edge, and on the heavy profiles
its best constant is u = 0.3 (as in SUMO), with u = 1 costing 1.2–2.4× more. Its errors sit at the knife edge
(profile 3 at u = 0.4: 173 vs 75; profile 26 at u = 0.6: 296 vs 200), where the members disagree by up to 200 veh h.
Open-loop model error is therefore not what makes the MPC release everything.

## 4. Experiment 2 — the 10-minute horizon is myopic
Best constant u under the MPC's own H-step objective at early states of the saved MPC episodes (ratio = cost of u = 1
over the best cost):

| profile, k | H = 10 | 20 (paper) | 40 | 60 | 120 |
|---|---|---|---|---|---|
| 26, k = 0 / 10 | 0.7 / 0.5 | 0.6 / 0.5 | 0.5 / 0.5 | 0.5 / 0.5 | 0.3 / 0.3 |
| 9, k = 0 / 10 | 0.9 / 0.9 | 0.9 / 0.9 | 0.9 / 0.6 | 0.6 / 0.3 | 0.3 / 0.3 |
| 22, k = 0 / 10 | 0.6 / 0.6 | 0.5 / 0.7 | 0.4 / 0.3 | 0.3 / 0.3 | 0.3 / 0.3 |
| 3, k = 0 / 10 | 0.4 / 0.4 | 0.4 / 0.3 | 0.4 / 0.3 | 0.3 / 0.3 | 0.3 / 0.3 |

With H = 20 the objective prefers u = 0.5–0.9 at the decisive first ten minutes of profiles 26, 9 and 22 — rates at
which SUMO breaks down (Sec. 3) — because holding vehicles costs TTS immediately while the breakdown's cost lands after
the horizon; u = 1 costs at most 11 % more than the best constant inside 10 min. Only H ≥ 60 (30 min) makes the
objective prefer u = 0.3 on every heavy profile. The terminal term cannot repair this: it charges Q_H + B_H (holding
vehicles) and nothing for a jammed mainline, so a heavier terminal weight pushes toward more release (the M12 sweep
found terminal = 5 and H = 40 useless, but that sweep ran with the saturating solver, so it did not settle the horizon
question). Once the jam exists (k ≥ 45) every horizon prefers u = 0 — the original MPC still held u = 1 there (Sec. 2).

## 5. Closed-loop model error along the MPC's own trajectories (profile 26)
Ensemble-mean prediction conditioned on the realized demand and ramp-inflow history of each episode:

| trajectory | mean u | jam steps | exit-flow bias (veh/h) | predicted − true vehicles served by the end |
|---|---|---|---|---|
| constant u = 0.3 (no breakdown, TTS 223) | 0.30 | 0 | −7 | −7 |
| PI-ALINEA (TTS 160) | 0.42 | 4 | −225 | −225 |
| original MPC (TTS 389) | 0.85 | 114 | +212 | +212 |
| CEM solver, H = 20 (TTS 370) | 0.47 | 102 | +559 | +559 |
| CEM solver, H = 60 (TTS 263) | 0.45 | 67 | +404 | +404 |

Along smooth, on-distribution inputs the plant is accurate; along the dithering sequences a per-step optimizer produces
(u jumping between ≈0.1 and ≈0.9 from one 30-s step to the next) it predicts 400–600 veh/h more exit flow than SUMO
delivers, i.e. it does not see the breakdown that its own inputs cause. The planner therefore keeps the merge at the
edge, the open-loop GRU state never learns from the measured jam, and the conservation backlog grows.

## 6. Experiment 3 — closed-loop variants in SUMO (seed 100, test profiles 26 / 3 / 9 / 0 / 18)
All variants share the Table II plant (seed-0 `ensemble_r5`, ensemble mean), the TTS objective, the offset
correction, the terminal term (0.5) and the perfect demand forecast; only the inner solver, the horizon and the input
parametrisation change (`m14/scripts/mpc_diag/diag_mpc.py`; the cost is parity-checked against the original solver).
"free u" = one decision variable per 30-s step; "pw6" = six piecewise-constant segments over the horizon; "du5" =
free u plus 5 (Δu)² per step; CEM = cross-entropy method, 64 candidates × 6–8 iterations; Adam = 30 steps, lr 0.1,
logits clamped to |z| ≤ 4, four starts (warm, zero, u = 0.3, u = 0.7), best predicted cost applied.

| controller | p26 | p3 | p9 | p0 | p18 | mean (5) | breakdowns |
|---|---|---|---|---|---|---|---|
| original MPC (paper: Adam, H = 20, unbounded warm start) | 389 | 256 | 329 | 66 | 22 | 212 | 4/5 |
| constant u = 1 | 306 | 306 | 251 | 43 | 22 | 186 | |
| constant u = 0.3 | 223 | 124 | 243 | 65 | 27 | 137 | |
| best constant per profile (oracle) | 200 | 75 | 243 | 42 | 22 | 116 | |
| PI-ALINEA (paper-tuned) | 160 | 121 | 140 | 33 | 22 | 95 | 0/5 |
| Adam bounded multi-start, free u, H = 20 | 370 | 215 | 361 | 37 | 22 | 201 | 4/5 |
| Adam bounded multi-start, free u, H = 60 | 370 | 207 | 309 | 86 | 23 | 199 | 4/5 |
| Adam bounded multi-start, free u, H = 120 | 320 | 151 | 311 | 78 | 23 | 177 | 4/5 |
| CEM, free u, H = 20 | 370 | 318 | 353 | 87 | 24 | 230 | 4/5 |
| CEM, free u, H = 40 | 364 | 77 | 354 | 90 | 24 | 182 | 3/5 |
| CEM, free u, H = 60 | 263 | 279 | 241 | 87 | 24 | 179 | 4/5 |
| CEM, free u, H = 120 | 355 | 215 | 310 | 44 | 24 | 189 | 4/5 |
| CEM, free u + du5, H = 60 | 160 | 136 | 145 | 32 | 22 | 99 | 2/5 |
| CEM, pw6, H = 20 | 325 | 79 | 105 | 30 | 22 | 112 | 1/5 |
| **CEM, pw6, H = 60** | **133** | **82** | **126** | **30** | **22** | **79** | 1/5 |
| CEM, pw6, H = 120 | 136 | 81 | 140 | 30 | 22 | 82 | 1/5 |
| CEM, pw6, H = 60, robust (max over members) | 141 | 86 | 120 | 30 | 22 | 80 | 1/5 |

Reading (one SUMO seed, five profiles; the three heavy ones carry the comparison):
- Fixing only the solver (bounded multi-start Adam or CEM at H = 20) removes the u = 1 lock-in but not the result:
  heavy-profile TTS stays at 215–370 because the 10-minute objective still asks for u ≈ 0.5 in the first ten minutes
  (Sec. 4) and the free per-step sequence dithers (Sec. 5).
- A longer horizon alone helps little with free per-step inputs (H = 60: 179; H = 120: 189 on the 5-profile mean) and
  gradient-based Adam does not benefit from it at all: the optimiser exploits the plant whatever the horizon.
- Smoothing the input (piecewise-constant segments or a Δu penalty) is the decisive change: with H = 60 the
  piecewise-constant MPC reaches 79 veh h on the five profiles (PI-ALINEA 95, original MPC 212) and is below
  PI-ALINEA on every profile (133 vs 160, 82 vs 121, 126 vs 140, 30 vs 33, 22 vs 22). The Δu-penalised free-u variant
  ties PI-ALINEA (99). Robust max over members adds nothing (115 vs 114 on the heavy three).
- Horizon and smoothness are both needed: pw6 at H = 20 still loses profile 26 (325), the profile whose breakdown cost
  arrives latest.
- Cost: with eleven runs sharing ten cores the pw6 / H = 60 solve took 3.6 s per control step (≈ 7 min per episode);
  alone it should be ≈ 1–1.5 s per step. The paper MPC took 0.4 s per step. A full Table II rerun (378 episodes) is
  ≈ 3–4 h wall on the Mac with eight workers.

## 7. Diagnosis and recommendation
Why the paper's MPC is bad while Surrogate-PPO is good with the same ensemble:
1. **Horizon.** 10 minutes with a 15-s-per-vehicle terminal term under-values preventing a breakdown whose cost lands
   20–40 minutes later; at the decisive first ten minutes of the heavy profiles the MPC's own objective asks for
   u = 0.5–0.9 (Sec. 4). PPO optimises the discounted full-episode return (γ = 0.99, ≈ 50 min).
2. **Solver.** Unbounded warm-started logits saturate and the MPC locks at u = 1 after the breakdown (Sec. 2), which is
   why it is worse than constant u = 1 on the heavy profiles.
3. **Model exploitation without state feedback.** A per-step optimiser over 20–120 free inputs finds dithering
   sequences for which the plant predicts 400–600 veh/h more exit flow than SUMO delivers (Sec. 5); the GRU state is
   driven by inputs only, the density offset cancels in the running cost, and there is no exit-flow correction. PPO's
   policy is a smooth state-feedback law trained with sampled ensemble members and action noise, its surrogate is
   fine-tuned on its own SUMO rollouts for five rounds, and its checkpoint is selected on SUMO validation; the MPC
   received no SUMO tuning or on-policy data at all (ALINEA / PI-ALINEA: 666 / 882 tuning episodes).
The open-loop plant is accurate (Sec. 3), so the paper's sentence attributing the MPC result to surrogate predictions
being "insufficiently reliable for online MPC planning" is not supported; the row measures the planner, not the model.

Recommendation: do not keep the current row as the paper's model-based baseline. Either (a) rerun the MPC arm with the
long-horizon piecewise-constant CEM solver (H = 60, six segments; `run_variant.py --solver cem --H 60 --n-seg 6
--cem-iters 8`) under the Table II protocol (three ensembles × 90 ID + 36 OOD episodes), report it honestly, and state
its extra information (perfect demand forecast) and online cost (≈ 1 s per step vs microseconds for the policy); or
(b) drop the row and describe the failure mode in the discussion. Option (a) is the stronger paper: on the heavy
profiles the fixed MPC already beats tuned PI-ALINEA, so the comparison with Surrogate-PPO becomes informative rather
than a strawman; whichever way it comes out, the surrogate is shown to be good enough for planning, which strengthens
the surrogate claim. Note the fixed MPC was tuned on nothing beyond these five profiles, so a validation-set check of
H ∈ {40, 60, 90} and segment count ∈ {4, 6, 12} (≈ 18 V episodes per setting) should precede the rerun and be charged
to its budget like the ALINEA grid.

## 8. Open items
- All variant runs finished; `m14/scripts/mpc_diag/aggregate.py` rebuilds `_progress/m14_mpc_diagnosis.json` and the table.
- Single SUMO seed and five profiles: enough to attribute the failure, not to replace Table II.
- The surrogate-PPO per-episode rows are on Drive, not on this Mac, so the per-profile comparison above uses PI-ALINEA.
