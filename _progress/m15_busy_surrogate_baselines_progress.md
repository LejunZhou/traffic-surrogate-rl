# Busier-ramp M15 experiment

**DeepONet-PPO had the lowest mean total time spent among the six surrogate-trained controllers on this busier-ramp three-lane road.** Relative to the open meter it saved 15.53 vehicle-hours per ID episode and 14.94 per OOD episode. GRU-direct came closest. Its gap to DeepONet was 1.95 vehicle-hours on ID and 4.40 on OOD, and both profile-clustered intervals included zero. This follow-up uses its own frozen demand family. The [earlier ACC varied-profile results](m16_dynamics_acc_progress.md) belong to the single-lane study.

## Closed-loop transfer to SUMO

Each of three PPO training seeds was evaluated on identical traffic, with 30 ID and 12 OOD profiles and three SUMO seeds per profile. The entries are mean total time spent per one-hour episode and sample SD across the three policy means. Lower is better. Each fixed control was run once per profile and traffic seed.

| PPO training plant or fixed control | ID TTS, veh-h | OOD TTS, veh-h |
|---|---:|---:|
| DeepONet | 99.84 ± 0.54 | 119.06 ± 2.80 |
| GRU-direct | 101.79 ± 0.51 | 123.46 ± 4.01 |
| MLP | 109.03 ± 10.09 | 137.72 ± 7.72 |
| Compact FNO | 109.02 ± 9.20 | 130.30 ± 5.62 |
| Calibrated CTM | 115.92 ± 6.96 | 138.45 ± 9.17 |
| Hybrid CTM | 115.91 ± 2.95 | 140.10 ± 5.07 |
| Fixed meter 0.8 | 116.50 | 135.96 |
| Open meter 1.0 | 115.37 | 134.00 |

A follow-up trained PPO directly in microscopic SUMO. At the matched budget of 962 training-plus-development episodes per seed, it averaged 145.65 ± 34.65 vehicle-hours on ID and 151.64 ± 22.41 on OOD. With 1,216 episodes, it averaged 120.33 ± 13.32 and 134.51 ± 8.49. [Direct SUMO-PPO comparison and paired intervals](m15_busy_direct_sumo_progress.md)

DeepONet reduced TTS relative to the open meter by 13.46% on ID (95% paired interval 8.43% to 17.62%) and 11.15% on OOD (6.74% to 15.04%). Relative to the E0-selected fixed meter of 0.8, the reductions were 14.30% (9.25% to 18.41%) and 12.43% (7.42% to 16.45%). The MLP and compact FNO were nearly tied on ID. FNO used 7.42 fewer vehicle-hours than MLP on OOD on average. The hybrid CTM discharge correction gave 0.01 fewer vehicle-hours than the calibrated CTM on ID and 1.65 more on OOD. Both CTMs averaged close to the open meter on ID and above it on OOD.

![Policy savings against the open meter with paired intervals](figures/m15_busy_surrogate_transfer.png)

The dots show the percentage of open-meter TTS saved. The bars give pointwise 95% bootstrap intervals from 5,000 resamples of policy seeds and shared demand profiles. Each profile retains its three traffic seeds. For MLP, FNO and both CTMs, the paired comparison against DeepONet favored DeepONet on each set. The ID interval for MLP only narrowly excluded zero. With GRU-direct as the tested model and DeepONet as the reference, the paired percentage reduction intervals were −4.27% to +0.01% on ID and −8.36% to +0.52% on OOD. The earlier ACC-style bootstrap, resampling episodes within each policy seed, gives narrower intervals and excludes zero for this pair. The profile-clustered analysis accounts for the common demand profiles across policies and supports a more cautious interpretation. These are pairwise intervals without adjustment for all model comparisons.

On the 25 ID profiles above the predefined merge-load threshold, DeepONet averaged 105.42 vehicle-hours versus 124.12 for the open meter. On the five lighter ID profiles the means were 71.91 and 71.64. The same pattern held on OOD, at 128.08 versus 146.04 on ten high-load profiles and 73.94 versus 73.81 on two lighter profiles. This is a descriptive split by offered demand.

## Pilot and measurement checks

The [isolated experiment](../m14/runs/m15_busy_baselines/) uses new profiles, policies and models on the original M15 road. The input audit verified 692 initial trajectories, split 482/103/107 and disjoint from all frozen policy-evaluation demand schedules. Twelve of the 60 distinct model-test profiles also occur in the model-training split. Model-test trajectories are held out, while policy ID and OOD profiles are separate. All 692 initial episodes had zero teleports and included an interval above 3,000 veh/h, with a maximum observed exit rate of 6,600 veh/h.

Ten of the twelve E0 profiles exceeded the lane-0 load threshold. Relative to the single best fixed meter setting, 0.8, the best hand schedule improved directly counted TTS by at least 15 vehicle-hours on four of twelve profiles. This fell short of the earlier six-profile goal. Both the shared profiles and the training budget were retained.

On 12 original M15 development profiles, replayed with two constant controls, the historical detector formula averaged 25.03 and 24.64 vehicle-hours for 0.9 and 1.0. Correctly including three through lanes gave detector estimates of 71.48 and 72.08. Direct one-second SUMO counts including waiting vehicles gave 85.77 and 87.46. These are measurements of the same 24 traffic runs. They establish why a historical M15 TTS value cannot be directly compared with the new scored policies.

## Demand and scoring

Each episode lasts one hour, with a decision every 30 seconds and measurements at 19 stations. The three-lane road has a 120 km/h ramp and a single meter that can release 1,800 veh/h. Mainline demand retains the M15 family. Constant ramp demand ranges from 750 to 1,250 veh/h. Ramp surges start from 500–850 veh/h, add 350–750 veh/h and peak at or below 1,400 veh/h. Seventeen of 18 development profiles, 25 of 30 ID profiles and 10 of 12 OOD profiles exceed the predefined merge-load threshold of 2,450 veh/h for mainline demand divided by three plus ramp demand. The OOD set contains four double peaks, four prolonged plateaus and four early ramp surges.

The primary outcome counts one second for each vehicle on the network, in the upstream ramp queue or awaiting mainline insertion. Ramp vehicles awaiting insertion remain in the upstream queue until SUMO admits them. PPO and development checkpoint selection use a detector-based reward with a conservation backlog and a 90-second warm-up. All final travel-time scores include the full hour. The fixed 0.8 control was selected on the 12 E0 profiles before any held-out policy comparisons.

## Initial prediction on 107 held-out trajectories

The five-member ensemble predicts a full one-hour trajectory from the recorded mainline demand and admitted ramp flow. Errors are averaged over trajectories. The reconstructed-return column uses the PPO reward, including its warm-up.

| Training plant | Relative density L2 error | Relative exit-flow L2 error | Relative return error |
|---|---:|---:|---:|
| DeepONet | 10.78% | 4.05% | 4.20% |
| GRU-direct | 10.69% | 4.04% | 4.58% |
| MLP | 15.26% | 4.80% | 8.34% |
| Compact FNO | 17.95% | 6.95% | 23.33% |
| Calibrated CTM | 18.35% | 4.97% | 6.24% |
| Hybrid CTM | 18.07% | 4.91% | 5.92% |

DeepONet and GRU-direct have 972,290 and 751,892 trainable parameters per member. The autoregressive MLP has 142,868 and the compact spatial FNO has 3,878. Both CTMs model aggregate traffic conservation and report per-lane density. Each ordinary CTM calibrates six physical parameters. Each hybrid starts from its corresponding calibrated member, holds the physics fixed, and fits five discharge coefficients. The comparison covers one architecture and fit protocol per model family.

The CPU run uses SUMO 1.27.1. A separate executable-based replay and a fresh run prepared with the experiment driver reproduced the stored traffic fields, rewards and directly counted TTS of 187.6208 vehicle-hours on a loaded pilot episode. The fresh preparation also reproduced all 60 development, ID and OOD demand schedules and traffic seeds. [Transport check](../m14/runs/m15_busy_baselines/transport_verified.json) · [Replica check](../m14/runs/m15_busy_baselines/replica_verified.json)

## Final model errors and simulation budget

The errors below evaluate each final fine-tuned ensemble on the same 107 held-out trajectories and then average over policy seeds. The selected policy can come from an earlier round. The budget includes all rounds run even if the selected policy came from an earlier one.

| Plant | Final density error | Final exit-flow error | Final return error | Selected rounds (seeds 0/1/2) | Rounds run | Charged SUMO episodes | Accounted hours per seed |
|---|---:|---:|---:|---|---|---|---:|
| DeepONet | 10.92% | 4.03% | 4.14% | 4 / 3 / 4 | 5 / 5 / 5 | 962 / 962 / 962 | 3.42 ± 0.04 |
| GRU-direct | 10.76% | 4.04% | 4.70% | 5 / 2 / 5 | 5 / 4 / 5 | 962 / 908 / 962 | 3.12 ± 0.11 |
| MLP | 16.78% | 4.81% | 7.81% | 4 / 4 / 4 | 5 / 4 / 5 | 962 / 908 / 962 | 0.67 ± 0.02 |
| Compact FNO | 17.38% | 6.57% | 12.17% | 5 / 5 / 4 | 5 / 5 / 5 | 962 / 962 / 962 | 0.84 ± 0.01 |
| Calibrated CTM | 19.52% | 5.12% | 5.25% | 3 / 3 / 4 | 5 / 5 / 5 | 962 / 962 / 962 | 0.87 ± 0.01 |
| Hybrid CTM | 18.14% | 4.85% | 5.19% | 3 / 5 / 5 | 5 / 5 / 5 | 962 / 962 / 962 | 0.86 ± 0.01 |

Each member started from its matched bootstrap sample of 482 initial training trajectories. The stored round files verify that each refit used this bootstrap sample and the latest 54 development trajectories. Earlier rounds carried forward through model weights. The fixed validation split contained 103 trajectories. Each round requested 300,000 PPO transitions and completed 307,200 under the vectorized rollout settings. All 18 policies together used 88 rounds and 4,752 development episodes. The initial 692 SUMO episodes were shared. The evaluation audit matched all 2,268 learned-policy episodes and 252 fixed-control episodes on profile and traffic seed. All 2,520 scored episodes had zero teleports.

Accounted compute sums initial data generation, model fitting, PPO and development evaluations. The hybrid includes its initial physical fits. Parallel work and machine contention affect these hours. Final held-out simulations are reported separately.

[Verified results and per-seed scores](m15_busy_surrogate_baselines_results.json) · [Experiment plan and reproduction command](../_plans/m15_busy_surrogate_baselines_plan.md) · [Raw study outputs](../m14/runs/m15_busy_baselines/runs/study/) · [Audit code](../m14/experiments/m15_busy/audit.py)
