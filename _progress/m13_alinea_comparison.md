# M13: matched ALINEA comparison

Policy: mix2, validation-selected round 4. Positive reduction means lower PPO TTS.

Plain ALINEA was newly simulated; PPO and PI-ALINEA use saved matched SUMO evaluations.

| Split | Baseline | Episodes per controller | PPO TTS | Baseline TTS | TTS reduction | 95% CI |
|---|---|---:|---:|---:|---:|---|
| test | ALINEA | 90 | 58.746 | 56.206 | -4.52% | [-11.99%, +3.58%] |
| test | PI-ALINEA | 90 | 58.746 | 55.203 | -6.42% | [-14.38%, +2.04%] |
| ood | ALINEA | 36 | 67.886 | 67.304 | -0.87% | [-7.25%, +6.73%] |
| ood | PI-ALINEA | 36 | 67.886 | 66.221 | -2.51% | [-7.85%, +4.12%] |

TTS is in vehicle-hours. Intervals resample demand profiles with all three seeds kept together; they do not quantify variation across independent policy-training runs.

ALINEA and PI-ALINEA parameters were selected using validation results. The PI variant remains the original main baseline; reporting plain ALINEA does not replace it.

The abstract's 18.2% and 20.5% figures compare against the initial surrogate-trained policy and must not be reused for either ALINEA comparison.
