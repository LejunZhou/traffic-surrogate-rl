# Why GRU-direct-PPO achieved lower mean TTS in one-lane SUMO

GRU-direct’s ID advantage is concentrated in a few costly breakdowns. Its OOD advantage comes mostly from reducing ramp waiting during sustained demand. The paired data do not establish that one surrogate architecture gives better control across training seeds.

![Contributions to paired TTS differences and OOD outcomes by demand family](../output/pdf/one_lane_gru_deeponet_diagnosis.png)

## Frozen policy replay

The 30 ID and 12 OOD demand profiles each have three SUMO seeds. Three independently trained PPO policies per family gave 270 ID and 108 OOD pairs. For both methods all 756 fresh one-hour SUMO replays reproduced the corresponding same-host episode TTS, return, mean action, breakdown flag, mean and maximum queue, and vehicles served exactly. Every pair has identical offered demand. Each TTS below is measured in vehicle-hours per episode. Positive differences favor GRU-direct.

| Final-policy result | ID | OOD |
|---|---:|---:|
| DeepONet-PPO mean TTS | 44.10 | 49.82 |
| GRU-direct-PPO mean TTS | 42.80 | 47.43 |
| Paired mean saving | 1.29 | 2.39 |
| Saving in ramp waiting | 0.784 | 1.900 |
| Saving on the mainline | 0.499 | 0.485 |
| Saving in mainline entry waiting | 0.010 | 0.009 |
| Mean meter setting, DeepONet → GRU-direct | 0.517 → 0.533 | 0.495 → 0.516 |
| Mean additional vehicles served by GRU-direct | 6.89 | 7.34 |
| Pairs with lower GRU-direct TTS | 125/270 | 57/108 |
| Profiles with lower GRU-direct mean TTS | 16/30 | 7/12 |
| Sustained breakdowns, DeepONet → GRU-direct | 7 → 0 | 1 → 0 |

The TTS decomposition uses the original 30-second integration of detector-estimated road occupancy, the ramp queue and the pending mainline entry queue. These components sum to the recorded TTS in every episode. The Table II mean queue uses one-second readings, so its absolute differences can differ slightly from the integrated waiting time. A sustained breakdown means that the maximum detector density exceeded 60 veh/km for ten consecutive 30-second intervals.

In the seven ID pairs with a breakdown under the DeepONet policy, GRU-direct saved 40.37 veh-h on average. Those pairs contributed 81.0% of the net ID saving. Across the other 263 pairs, it saved 0.25 veh-h. Six of the seven breakdowns belonged to DeepONet policy seed 2. Seed 0 achieved the lowest ID TTS of any individual policy, 41.34 veh-h for DeepONet. The paired ID savings for seeds 0, 1 and 2 were −1.40, +3.51 and +1.76 veh-h.

The OOD saving persisted at 2.31 veh-h across the 107 pairs without a breakdown. Ramp waiting accounted for 79.4% of the full OOD saving. The strongest pattern was on all four plateau profiles. Their individual savings were 9.02, 3.91, 1.17 and 7.48 veh-h, averaging 5.39. The double-peak and early-surge groups averaged 1.28 and 0.52, respectively. Each profile-level result averages all nine training-seed and traffic-seed combinations. Paired OOD savings by training seed were +3.40, +3.88 and −0.10 veh-h.

The prior paired hierarchical-bootstrap intervals for the percentage TTS reduction were −3.43% to +8.73% on ID and −0.37% to +10.36% on OOD. The profile-block sensitivity intervals also include zero. There are three independent training seeds. Subgroup counts and the TTS accounting are descriptive.

## Prediction on the actual policy trajectories

For each seed we loaded the original five-member surrogate ensemble used by PPO **during its selected training round**. The checkpoint manifest and the round log identify DeepONet rounds 5, 3 and 4 and GRU-direct rounds 4, 3 and 3. Their input ensembles precede those rounds by one fine-tuning step. Each ensemble was given both policies' recorded mainline demand and admitted ramp flow on every matched scenario. Predictions use the mean over members, with the same clipping as the archived plant evaluation. The study makes 1,512 trajectory predictions from 756 SUMO replays. The density and exit-flow entries are means of per-trajectory relative L2 errors. Merge density MAE uses detectors at 1.2, 1.3 and 1.4 km around the 1.3 km merge.

| Predictor and trajectories | Density error | Exit-flow error | Merge density MAE (veh/km) | Mean signed on-road time error (veh-h) |
|---|---:|---:|---:|---:|
| DeepONet, ID | 19.77% | 4.76% | 3.24 | +1.31 |
| GRU-direct, ID | 20.09% | 4.45% | 3.32 | +1.16 |
| DeepONet, OOD | 23.22% | 5.36% | 4.04 | +2.66 |
| GRU-direct, OOD | 20.68% | 5.14% | 3.70 | +1.31 |

The OOD density improvement appeared separately on each policy family’s SUMO trajectories. Both predictors missed all eight actual sustained breakdowns when scored on the recorded boundaries using the ensemble-mean field. DeepONet gave eleven false alarms on ID and GRU-direct gave seven. Neither produced a false alarm on OOD.

The earlier baseline study reports errors on 101 different, common held-out behavior trajectories using the **last** fine-tuned ensemble per seed. There density errors were 18.18% for DeepONet and 18.23% for GRU-direct, exit-flow errors were 4.99% and 4.81%, and reconstructed-return errors were 4.71% and 6.61%. The two diagnostics evaluate different ensembles and traffic distributions.

Both models observe the same boundary histories and have a two-layer, 128-unit GRU encoder and a normalized time input. GRU-direct decodes onto the 19 fixed detector locations and the exit flow. DeepONet combines branch features with a spatial and temporal coordinate trunk. The fixed-grid design is a plausible reason for the OOD prediction differences. The data also allow effects from capacity (751,892 versus 972,290 parameters per member), the PPO optimization path and different on-policy aggregation trajectories. The terminal controller means alone do not isolate these effects or assess transfer to new detector locations.

## Before and after SUMO-guided data aggregation

An additional 378 SUMO evaluations used the three saved pre-aggregation GRU policies. Each checkpoint was byte-identical to the top surrogate-ranked policy in round one, before any SUMO selection. They were paired by seed, profile and traffic seed with the 378 archived DeepONet pre-aggregation episodes. Both families started from the same 692 SUMO trajectories. All evaluation sidecar checksums and offered-demand matches passed.

| Stage | DeepONet ID | GRU-direct ID | DeepONet OOD | GRU-direct OOD |
|---|---:|---:|---:|---:|
| Pre-aggregation | 53.33 ± 2.93 | 50.75 ± 3.84 | 55.86 ± 1.49 | 55.01 ± 1.97 |
| Final selected policy | 44.10 ± 2.61 | 42.80 ± 0.20 | 49.82 ± 2.23 | 47.43 ± 0.61 |

The GRU-direct mean was lower at both stages. Its pre-aggregation advantages of 2.58 veh-h ID and 0.85 veh-h OOD correspond to reductions of 4.83% (paired 95% interval −0.15% to +11.47%) and 1.53% (−3.00% to +5.88%). The pre-aggregation policies in both families had zero breakdowns. Subsequent PPO training, trajectory aggregation and SUMO checkpoint selection together narrowed the observed ID difference and widened the OOD difference. Their individual contributions were not measured separately.

The fixed-grid decoder is attractive when only these 19 detectors matter. Establishing whether it causes the transfer difference requires a comparison that controls parameter count, training trajectories and PPO randomness.

[Paired episode results and source replay data](../m14/runs/gru_deeponet_diagnosis/) · [Cross-prediction and TTS reconstruction](../m14/scripts/analyze_gru_deeponet_transfer.py) · [Pre-aggregation seed results and intervals](../m14/runs/gru_deeponet_diagnosis/preaggregation.json) · [Original matched study and its paired intervals](m16_dynamics_acc_progress.md)
