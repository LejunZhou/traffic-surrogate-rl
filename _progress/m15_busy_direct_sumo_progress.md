# Direct SUMO-PPO on the busier three-lane M15 road

The direct comparator trains the same PPO policy on microscopic SUMO transitions. The six surrogate methods in the [original three-lane comparison](m15_busy_surrogate_baselines_progress.md) train PPO against their respective models and evaluate the selected policies in SUMO.

## Held-out microscopic traffic results

**At the matched simulator budget, DeepONet-PPO saved 45.82 vehicle-hours per ID episode and 32.58 per OOD episode compared with direct SUMO-PPO.** Extending direct PPO to the standard 1,000 training episodes narrowed the gaps to 20.49 and 15.45 vehicle-hours. Both policies were scored in microscopic SUMO. Each ID mean covers 30 profiles and each OOD mean covers 12, with three common traffic seeds per profile. The table reports mean vehicle-hours ± sample SD across three PPO training seeds.

| Controller | Training and development SUMO episodes per seed | ID TTS | OOD TTS |
|---|---:|---:|---:|
| DeepONet-PPO | 692 initial + 270 development = 962 | 99.84 ± 0.54 | 119.06 ± 2.80 |
| Direct SUMO-PPO, matched | 800 training + 162 development = 962 | 145.65 ± 34.65 | 151.64 ± 22.41 |
| Direct SUMO-PPO, standard | 1,000 training + 216 development = 1,216 | 120.33 ± 13.32 | 134.51 ± 8.49 |
| Open meter | Fixed control | 115.37 | 134.00 |

Compared with direct PPO at 962 episodes, DeepONet reduced TTS by 31.45% on ID (95% paired interval 7.19% to 43.82%) and 21.49% on OOD (7.39% to 32.46%). Compared with direct PPO at 1,216 episodes, the reductions were 17.03% on ID (5.96% to 26.32%) and 11.49% on OOD (2.36% to 19.23%). Intervals resample the three policy seeds and shared demand profiles, keeping each profile’s traffic-seed triple intact. Percentages use direct PPO as the denominator.

Direct PPO was sensitive to the training seed. Seed 0 selected the same episode-720 policy at both budgets. Seeds 1 and 2 selected the episode-960 policies when the additional training and checkpoint choices became available. Across seeds, mean ramp queues fell from 66.7 to 40.3 vehicles on ID and from 66.2 to 47.9 on OOD. DeepONet averaged 19.2 and 32.2 vehicles. At the larger budget direct PPO averaged 4.96 vehicle-hours above the open meter on ID and 0.51 above it on OOD. Both paired intervals for direct PPO versus the open meter included zero.

| Seed | Matched selected episode | Matched ID / OOD TTS | Standard selected episode | Standard ID / OOD TTS |
|---:|---:|---:|---:|---:|
| 0 | 720 | 106.16 / 126.06 | 720 | 106.16 / 126.06 |
| 1 | 800 | 159.84 / 161.06 | 960 | 132.59 / 143.04 |
| 2 | 800 | 170.95 / 167.81 | 960 | 122.24 / 134.43 |

All 3,000 training episodes completed. The audit verified 648 development episodes and 630 newly scored final episodes (450 ID, 180 OOD). Sharing seed 0's identical checkpoint between budgets avoided 126 duplicate final simulations. All final episodes had zero teleports. The direct checkpoint selections were also identical under the surrogate evaluator’s −150 cutoff. For one development episode, a separate SB3 evaluation through the SUMO executable reproduced the native evaluator’s 195.9111 vehicle-hours and agreed on return to the precision of the monitor. [Per-seed results, intervals and checkpoint hashes](m15_busy_direct_sumo_results.json)

## Protocol

Each direct training seed collects 1,000 one-hour episodes, with 120 actions per episode. Decisions use the same observation channels and scaling, lane-corrected reward with a 90-second warm-up, action bounds, and policy architecture as the three-lane study. The direct runs use the common density mean 12.576 and standard deviation 5.361 from the 482 initial training trajectories. The simulator budgets below count newly collected direct training and validation episodes conditional on these shared preprocessing statistics.

The matched selection uses 800 training episodes and devotes 162 simulator episodes to evaluating nine checkpoints. This matches DeepONet’s 962 charged SUMO episodes per seed. The standard M14 direct protocol trains for 1,000 episodes and evaluates 12 checkpoints on 18 development profiles, for a total of 1,216. The two selections share a continuous training run per seed. For the matched selection, all eligible checkpoints fall between episodes 160 and 800. For the standard selection, they fall every 80 episodes from 80 through 960. Each budget selects by mean development return among checkpoints with no return below −250, or by the highest mean return if all checkpoints violate that floor. The held-out score is the one-second count of total vehicle-hours over the entire episode, including waiting vehicles.

The frozen snapshot's training ledger writes a fallback grid label when terminal step information lacks the profile ID. The training environment samples from the configured demand family on reset. The direct audit checks the uninterrupted seeded demand stream against the frozen development and evaluation schedules and verifies its endpoint against the microscopic simulator’s on-disk route. The current training ledger retains the reset profile label and uses the road-specific breakdown threshold. The held-out evaluation records include each actual demand profile and traffic seed.

## Reproduction

From the repository root, after completing the six-surrogate M15 benchmark, run the direct training, deterministic validation, held-out scoring and audit with the project interpreter. The experiment driver uses a separate native simulator per policy seed.

```sh
.venv-traffic-rl/bin/python m14/experiments/m15_busy/direct_sumo.py --run m14/runs/m15_busy_baselines
```

[Experiment plan](../_plans/m15_busy_direct_sumo_plan.md) · [Direct PPO driver](../m14/experiments/m15_busy/direct_sumo.py) · [Results audit](../m14/experiments/m15_busy/audit_direct.py)
