# DeepONet density and exit flow on the M15 three-lane freeway

The [Figure 2-style comparison](../output/pdf/m15_deeponet_field_demo.pdf) shows three held-out microscopic SUMO runs, using the seed-0 DeepONet-PPO controller from the busier-ramp study. The figure uses the four-panel layout of the DeepONet illustration included in the ACC manuscript source. [Full-resolution PNG](../output/pdf/m15_deeponet_field_demo.png)

The seed-0 study selected the round-4 policy on development data. The plotted prediction is the mean of the five DeepONet members used to train that policy, from the ensemble saved after round 3. Each replay reproduced the archived SUMO TTS, return, served-vehicle count, peak density, mean action and number of intervals above the breakdown threshold. DeepONet receives the recorded mainline demand and ramp flow admitted onto the ramp. Ramp arrivals are plotted for context. Density is the mean over through lanes at 19 detector positions. Exit flow counts vehicles leaving the network across all lanes. Each time bin spans 30 seconds.

| Held-out episode | Profile / traffic seed | Density relative L2 | Exit-flow relative L2 | Peak SUMO / DeepONet density (veh/km/lane) | SUMO breakdown onset |
|---|---|---:|---:|---:|---|
| Typical ID, peak demand | 1 / 101 | 6.7% | 3.2% | 19.4 / 18.7 | None |
| Congested ID, peak demand | 6 / 100 | 13.9% | 4.1% | 35.7 / 20.0 | 48.5 min |
| Congested OOD, plateau demand | 7 / 101 | 21.8% | 4.9% | 38.0 / 22.5 | 33.5 min |

The typical ID example was closest to median SUMO TTS among the 90 frozen ID episodes. Each congestion example had the most 30-second intervals above 30 veh/km/lane among episodes meeting the sustained breakdown criterion in its own split. Ties are broken by profile index and traffic seed. Under this seed-0 controller, 2 of 90 ID and 2 of 36 OOD runs qualified. Case selection uses SUMO outcomes alone. The two congestion examples show how the mean prediction stays below the breakdown threshold even as the measured dense region spreads upstream. For the plateau episode, SUMO spent 30 intervals above threshold and the predicted field spent zero.

To reproduce the figure from the archived run, execute the following command from the repository root.

```sh
.venv-traffic-rl/bin/python m14/experiments/m15_busy/plot_field_demo.py
```

[Plot and replay code](../m14/experiments/m15_busy/plot_field_demo.py) · [Three-lane policy comparison](m15_busy_surrogate_baselines_progress.md)

## Single-row ACC illustration for the sustained-congestion study

[Congestion-trained DeepONet PNG](../output/pdf/m15_deeponet_demo_augmented.png) · [PDF](../output/pdf/m15_deeponet_demo_augmented.pdf) · [Original DeepONet on the same run](../output/pdf/m15_deeponet_demo_original.pdf)

Both versions follow the supplied 2550 × 625 pixel reference. The four panels show mainline and ramp inputs, SUMO density, boundary-only DeepONet density, and aggregate exit flow. Both heatmaps and both model versions share a 0–55 veh/km/lane scale. The dashed line marks the merge at 1,300 m.

The selected blind episode is `blind_0173`, demand profile 6300362 and traffic seed 6300495. Among the 47 scheduled-meter episodes with a sustained queue, this run had the median measured duration of 33.0 minutes. Ties were resolved by episode name before calculating model errors. It is an open-loop meter example. Predictions use only the recorded mainline demand and admitted ramp flow. The original five-member seed-0 ensemble is from round 3. The congestion-trained figure uses the development-selected augmented checkpoint with the 75% trained / 25% original density blend.

| Quantity | SUMO | Original DeepONet | Congestion-trained DeepONet |
|---|---:|---:|---:|
| Peak density (veh/km/lane) | 50.07 | 44.10 | 43.60 |
| Sustained congestion duration (min) | 33.0 | 32.5 | 32.5 |
| Density relative L2 error | — | 24.99% | 22.91% |
| Exit-flow relative L2 error | — | 4.39% | 4.39% |

The run has 19 detectors and 120 half-minute intervals. The models' exit-flow predictions agreed at every interval, and all three measured or predicted durations matched the archived evaluation. Rebuild both figures with `.venv-traffic-rl/bin/python m14/experiments/m15_busy/plot_single_field_demo.py`. [Plot source](../m14/experiments/m15_busy/plot_single_field_demo.py) · [Full held-out study](m15_queue_duration_progress.md)

## Second single-row example with recovery

[Congestion-trained DeepONet PNG](../output/pdf/m15_deeponet_demo_augmented_recovery.png) · [PDF](../output/pdf/m15_deeponet_demo_augmented_recovery.pdf) · [Original DeepONet on the same run](../output/pdf/m15_deeponet_demo_original_recovery.pdf)

Episode `blind_0103` uses demand profile 6300212 and traffic seed 6300345. It had the median SUMO sustained duration among 21 other held-out scheduled-meter runs with a sustained queue and all detectors at or below the breakdown threshold during the final five minutes. The selection used SUMO observations alone. SUMO recorded 21.5 minutes of sustained congestion. The congestion-trained model predicted 26.5 minutes, covering all 21.5 observed minutes. Its density and exit-flow relative L2 errors were 29.61% and 5.77%. The original ensemble predicted 27.5 minutes, with 30.50% density error and the same exit flow. The single-row PNG and PDF exports for both episodes now show numeric density colorbars without unit titles.
