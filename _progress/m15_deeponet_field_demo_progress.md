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
