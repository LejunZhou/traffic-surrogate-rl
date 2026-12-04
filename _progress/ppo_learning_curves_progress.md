# PPO learning curves: progress

- Local September 25 M14 snapshot contains round histories and sparse evaluated
  checkpoints, but not detailed PPO progress CSVs.
- Local CTM audit deliberately excluded training logs; full artifacts remain
  in the authorized Drive project.
- Checking original exports for measured training-time logs. Excluding older
  demo and smoke runs from the current experiment comparison.

## Completed 2026-10-09

Retrieved the original logs using the authorized Colab notebook and mounted
Drive. No training or evaluation was launched. The archive contains 265 files
from 37 run folders; every extracted file was checked against its manifest hash.
Archive SHA256: `7207df6bbba72030f562abbf69b1c48a97c3f8178f1e189de9df4c5fa836a2de`.

Saved the archive and raw logs in `runs/ppo_learning_curves_20261009/`.
Reproduce the six-panel PNG/PDF, normalized CSV, and provenance JSON with:

```sh
.venv-traffic-rl/bin/python m14/scripts/plot_saved_ppo_learning_curves.py
```

Outputs are in `_progress/figures/ppo_learning_curves_20261009/`.
Visually checked the rendered figure. Validated finite returns, nondecreasing
session clocks, and 120 control steps per completed training episode.

| Method | Seed | Logged training episodes | Logged PPO process hours |
|---|---:|---:|---:|
| Surrogate-PPO | 0 | 12,800 | 2.416 |
| Surrogate-PPO | 1 | 12,800 | 0.517 |
| Surrogate-PPO | 2 | 10,240 | 0.421 |
| SUMO-PPO | 0 | 1,278 | 6.064 |
| SUMO-PPO | 1 | 1,200 | 5.635 |
| SUMO-PPO | 2 | 1,200 | 5.677 |
| CTM-PPO | 0 | 24,000 | 1.748 |
| CTM-PPO | 1 | 23,936 | 1.586 |
| CTM-PPO | 2 | 28,032 | 1.661 |

### Accounting and interpretation

- Returns come from each method's training environment, not the frozen SUMO
  ID/OOD test. Differences in return level cannot establish test performance.
- Each line is one policy seed; the plotted value is a trailing 100-episode
  mean computed from raw Monitor rewards. Smoothing restarts at every session
  boundary. No pooled mean or uncertainty band is inferred.
- Episode counts include actual logged work later lost during checkpoint
  rollback. SUMO seed 0 includes 78 repeated episodes and CTM seed 0's first
  extension includes 48. SUMO uses only the 1200-episode run folders, which
  already contain the copied 1000-episode histories, avoiding double counting.
- Time sums logged session durations, taking the maximum of the last Monitor
  timestamp and final recorded PPO elapsed time. It includes time recorded in
  the PPO process, including in-process validation callbacks. It excludes
  between-session downtime, data generation, surrogate fitting/recalibration,
  external SUMO development evaluation, and final test evaluation. Unlogged
  startup/shutdown time is not reconstructed. This is not Table II's total
  pipeline cost and is not a hardware-matched speed benchmark.
- Curves are chronological training effort across rounds, not a single
  uninterrupted policy trajectory. Surrogate models can change between
  rounds. CTM extensions fork the selected round-1 parent, not the final
  round-3 checkpoint; a line break and annotation make this explicit.
- Surrogate seeds 0/1 have five rounds and seed 2 has four. CTM includes all
  three original rounds and every saved extension/top-up session.
- No paper files or reported test results were changed.

### Two-method figure requested afterward

Generated and visually checked `surrogate_vs_sumo/ppo_learning_curves.png` and
`.pdf` under the same figure directory. This version shows only Surrogate-PPO
and SUMO-PPO, preserving the same raw data, smoothing, seeds, and time accounting.
Reproduce by adding `--methods Surrogate-PPO SUMO-PPO --out
_progress/figures/ppo_learning_curves_20261009/surrogate_vs_sumo` to the command.

The next requested version keeps only seeds 1 and 2 and removes all footer
notes. Generated and visually checked PNG/PDF in `surrogate_vs_sumo_seeds12/`
using `--methods Surrogate-PPO SUMO-PPO --seeds 1 2 --no-footer`. Data and
smoothing are unchanged; plot limits adapt to the retained seeds.

Latest requested display caps Surrogate-PPO at 10,000 episodes in both episode
and time panels, retaining the full SUMO-PPO curves. The prior 944-episode request
was superseded before execution. PNG/PDF are in `surrogate_vs_sumo_seeds12_10k/`,
using the previous options plus `--surrogate-max-episodes 10000`. The source CSV
retains all episodes and the provenance JSON records the display cutoff.

### Corrected apparent gaps, without retraining

The user asked about incomplete curves and chose to correct the existing plots
after the audit identified the cause. A full 100-episode rolling window had
omitted the first 99 points in every session; the raw Monitor rewards existed.
Added `--min-periods 1` to show an expanding mean for the first 99 episodes of
each session, then the same trailing 100-episode mean. Segment boundaries remain
separate so model changes and checkpoint resumptions are not blended. Initial
values may be noisy because they average fewer episodes.

Saved the corrected figure in `surrogate_vs_sumo_seeds12_10k_complete/` with the
same seed, cutoff, and footer choices. Validated all 25,440 source records against
the prior export: episode numbers and raw returns match exactly, every corrected
average is finite, and all previously displayed averaged values are unchanged
(maximum absolute difference 0). Visually checked the PNG. No new Colab run was
launched. The CSV contains full logged histories; the display cutoff remains
10,000 episodes for Surrogate-PPO and all 1,200 episodes for each SUMO-PPO seed.

Latest figure uses exactly `Training TTS` as the y-axis label. Verified every
included run config has TTS reward, scale 1, and zero terminal penalty; plotted
negative return to obtain positive training-environment TTS. Saved PNG/PDF in
`surrogate_vs_sumo_seeds12_10k_tts/` with `--training-tts`; other display choices
are unchanged. The CSV retains original returns, with conversion recorded in
provenance. Lower plotted TTS is better.
