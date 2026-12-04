# M14 calibrated CTM-PPO baseline

User request (2026-10-01): implement calibrated LWR/CTM-PPO first and provide a runnable Colab notebook.

## Scope

- Preserve the current M14 60 km/h ramp scenario, PPO architecture, observation/reward/queue conventions, frozen policy-development and final ID/OOD profiles.
- Implement a conservative finite-volume triangular-fundamental-diagram CTM with upstream waiting, a metered ramp source, and an explicitly labeled optional capacity-drop extension.
- Calibrate using existing round-0 training trajectories; select on surrogate validation trajectories. Never fit/select on final policy test/OOD profiles or surrogate-test trajectories.
- Integrate CTM with the current batched PPO environment. Support SUMO development-set checkpoint selection and bounded on-policy recalibration with recorded budgets.
- Deliver a separate Colab workflow and uploadable source archive, reusing the user's existing Drive round-0 dataset without overwriting the previous study.

## Verification and continuation gates

1. Solver conservation, physical bounds, causality, independent batched states, cache/full replay parity.
2. Split/provenance guards and bounded synthetic calibration smoke check.
3. Short PPO training, development selection, SUMO transfer evaluation where the local simulator is available; keep smoke outputs separate from scientific results.
4. Notebook syntax/schema, source archive contents, targeted tests and relevant existing contracts.
5. Full Colab experiment is user-run. Calibration diagnostics precede expensive PPO; final results remain unmeasured until that run completes. Poor CTM fit is reported, not hidden by test-set tuning.

## Outputs

- `m14/src/surrogate/ctm.py`, `calibrate_ctm.py`, CTM config and tests.
- `m14/scripts/run_ctm_baseline.py`, calibration CLI, environment loading support.
- `colab/m14_ctm_ppo.ipynb`, `m14/docs/ctm_baseline.md`, uploadable source archive.
- Durable progress in `_progress/m14_ctm_baseline_progress.md`.

## 2026-10-02 — Table II integration

- Retrieve the completed three-seed evaluation artifacts from Drive and verify completion hashes, selected policy identities, frozen profile inventories, and scenario settings.
- Recompute TTS and one-second episode queue statistics from raw JSONL, averaging within each policy seed and reporting mean and sample SD across seeds.
- Add the calibrated CTM-PPO row and a concise model/cost note to Table II. Confirm the SUMO episode count against the ledgers; leave summed compute unavailable if the existing cost convention cannot be reconstructed.
- Check the nested paper diff and LaTeX source. Record compilation as unverified if no compatible compiler is available.
