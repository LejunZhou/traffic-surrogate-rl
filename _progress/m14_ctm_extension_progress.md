# CTM-PPO additional-budget study progress

## 2026-10-02 — preparation

- User confirmed one additional hour of PPO training per policy seed.
- Existing baseline stops after three rounds and its request fingerprint forbids changing the budget in place. A separate extension preserves its source artifacts and results.
- Plan: `_plans/m14_ctm_extension_plan.md`. New output directory: `m14/runs/ctm_ppo_extended_1700k` in the existing Drive project.
- Estimated additional PPO budget: 1.7 million steps per seed, approximately one hour at the measured throughput. Actual runtime may differ as learning progresses.
- Added `m14/scripts/extend_ctm_ppo.py`: parent/source/config/policy/model hash checks; separate outputs; fixed selected CTM; development-only selection among three globally ranked new checkpoints and the original policy; final evaluation after selection; cumulative original plus extra runtime/episode accounting. If the initial segment finishes before 3600 s, 240000-step segments continue from its final policy until the minimum PPO time is reached. Original source and training driver are unchanged.
- Three targeted orchestration checks passed, covering time-budget top-up, parent-versus-child selection, checkpoint pooling across resumed segments, parent preservation, completed-run idempotence, and catastrophic-candidate exclusion.
- Real local smoke passed: loaded the original selected seed-0 policy and calibrated CTM, performed 96 PPO steps with reduced rollout settings, evaluated the CTM at steps 48/96, and verified checkpoint ranking. Smoke data stay under `m14/runs/ctm_extension_smoke`; they are not research results.
- Colab dependency setup completed on the connected CPU runtime and exactly matches the original torch/SB3/Gymnasium/NumPy/PyYAML/SUMO versions.
- Uploaded `runs/ctm_delivery/m14_ctm_extension.zip` (7813 bytes), SHA256 `360fec4d753bf7063f61774021b8694a87f7226226e2a0b95988eadf86caa2aa`. It contains only the new driver and audited cost/provenance inputs. Training launch remains pending.

## 2026-10-02 — launched in Colab

- Started the foreground extension pipeline at approximately `2026-10-02T20:03:37Z` (13:03 Pacific), in the existing authorized notebook: https://colab.research.google.com/drive/1h0UQ6o2l9-fKHbMNZoG3oCbD1hoa-lsw . New setup and run cells are appended after the original completed study and its audit.
- Verified uploaded bundle digest, per-file inventory hashes, exact package versions, original parent/config/model/policy identities, and separate study directory. Colab output confirms seed 0 segment 1 started with 1,700,000 requested steps on the original selected plain CTM.
- Durable driver log: `MyDrive/m14_ctm_baseline/notebook_logs/20261002T200337Z_ctm_ppo_extension.log`. Per-seed PPO logs live at `m14/runs/ctm_ppo_extended_1700k/seed_N/ppo_extra*/train.log`, with progress CSV and checkpoints beside them.
- The running notebook displays PPO steps/FPS/update counts every 20 seconds when progress changes. It will run seeds 0/1/2, development selection, final SUMO evaluation, and report in order; failures stop the cell. A runtime interruption still requires resume. The launch cell source is saved locally at `runs/ctm_delivery/ctm_extension_run_cell.py`.
- Target is at least 3600 recorded seconds of successful additional PPO process time per seed, finishing the current segment. Expected total training accounting is above six hours per seed after adding development evaluation; actual measured cost and final metrics remain pending.
- Combined continuation and existing adaptive-driver tests: **4 passed**. No paper results were changed for this extension.
- Live startup verified: seed 0 reached 23040 additional steps at about 496 FPS, with PPO update count increasing from 154 to 159 (the loaded policy retains its prior update counter). Training is active, not merely queued. Screenshot: `runs/ctm_delivery/ctm_extension_running.jpg`.

## Parallel runtime migration (2026-10-02, about 13:14 Pacific)
- User requested three separate Colab runtimes.
- Created dedicated seed-1 notebook `1WFrr8QQYUfVJP6-atqQgcPVWAWI5zUH5` and seed-2 notebook `1qiuUDuS0QYyo_HnEYxvvz3SWiRB9Y6pv`; both allocated 2-core CPU runtimes, mounted existing Drive, and passed exact dependency-version checks.
- Seed 1 host: `87c4a98f167b`; seed 2 host: `1adb756545bf`.
- New `scripts/run_ctm_extension_worker.py` preserves request provenance and runs only one seed per output lock. Three worker-isolation tests plus three extension tests passed (6 total).
- Seed 1 launcher started 20:13:23Z; seed 2 20:13:31Z.
- Interrupted old sequential launcher after about 595 notebook seconds to prevent duplicate seeds 1/2. Confirmed its process group stopped. Preserved checkpoints and charged interrupted PPO as a conservative upper bound, with 27.873 s uncertainty interval explicitly retained in the journal.
- Local reproducible launch cells: `runs/ctm_delivery/ctm_worker_s{0,1,2}_cell.py`; migration cell also saved there. Parent baseline code/artifacts and frozen extension script unchanged.
- Seed 0 resumed from `ppo_surrogate_240000_steps.zip` using its dedicated worker at 20:15:26Z, host `e1dc0615d8bd`. Observed new progress at 247680 steps, proving continuation beyond the retained checkpoint.
- All three live workers verified concurrently around 13:16 Pacific: seed 0 at 247680; seed 1 at least 23040; seed 2 at 46080. Notebook tabs retained; independent CPU hosts and outputs confirmed.
- Screenshots saved as `runs/ctm_delivery/ctm_parallel_seed{0,1,2}_running.jpg`. No final metrics yet; aggregate only after all three worker summaries finish.

## Serialization recovery (2026-10-02, about 14:37 Pacific)
- Live status: all PPO segments completed. Successful PPO wall time: seed 0 64.54 min (plus separately accounted migration interruption), seed 1 64.60 min, seed 2 67.98 min.
- All workers hit strict-JSON serialization failure while writing the selected-policy marker after development evaluation. Cause: profile_eval represents recovery_rate as NaN when no breakdown occurs; extension retained this optional statistic in its candidates list. Selection scores and TTS are finite.
- Added `recover_ctm_extension_serialization.py`, a narrow serialization adapter for recovery_rate only when breakdown_rate==0. All other nonfinite values remain errors. No changes to frozen source/request fingerprints or selection rules. Recovery asserts completed PPO budget, completed development request, and refuses to start new PPO segments; the existing evaluator verifies hashes and reuses cached development episodes.
- Serialization, seed-isolation, and continuation tests: 10 passed. Launched recovery on the same three independent runtimes; final test/OOD evaluation pending live confirmation.
- Development results for seeds 0/1 favor original policies over all three extended candidates. No final-result improvement claimed.
- Recovery verified on all three runtimes at about 14:38 Pacific: each reused all 72 development episodes, wrote the selected-policy marker, and entered frozen SUMO test evaluation. No PPO retraining occurred.
- All three selected the parent policy: development returns -62.0662, -69.0256, -68.1028 for seeds 0/1/2. Extra training did not produce a preferred candidate under the frozen development selection rule.
- Estimated remaining final test + OOD evaluation: 25–35 minutes, subject to Colab throughput. Screenshot: `runs/ctm_delivery/ctm_final_evaluation_resumed.jpg`.

## Extended-only final evaluation (2026-10-02 15:11 Pacific)
- User asked to report longer-trained policies themselves, excluding the retained parents.
- Added `scripts/evaluate_ctm_extended_only.py`: reads the verified completed extension candidates, applies the original selection rule among extended candidates only, asserts selected weights differ from the parent, and saves a new frozen request before final evaluation.
- Launched independently for seeds 0/1/2 at 22:11:35/36/37Z in the same three Colab runtimes. Outputs: `runs/ctm_extended_only_s0`, `_s1`, `_s2`. Original parent-inclusive outputs are preserved.
- Paper not changed by this request. ID/OOD results pending; do not label development TTS as test TTS.
