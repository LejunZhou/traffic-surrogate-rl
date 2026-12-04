# M14 calibrated CTM-PPO progress

Plan: `_plans/m14_ctm_baseline_plan.md`.

## 2026-10-01 — implementation

- Confirmed the current M14 scenario uses a 60 km/h ramp, 19 detector stations, 30 s controls, 3600 s episodes, and the shared PPO configuration.
- Existing SurrogateVecEnv supports injected plant instances and incremental per-environment state; CTM can reuse the outer queue, observation, and reward code.
- Implementation split into solver/adapter, calibration, Colab/documentation, and workflow integration.
- Existing unrelated working-tree changes are preserved. No paper changes or full research training are part of this request.
- Local environment has NumPy/PyTorch/SB3 but no SciPy; calibration will avoid a new optimizer dependency. SUMO executable not initially on PATH; local smoke availability is being checked.

## Completed implementation

- Conservative batched CTM with a capacity-capped triangular fundamental diagram, upstream waiting, ramp travel and receiving-constrained merge waiting, CFL substeps, and an optional hysteretic capacity-drop extension.
- Current M14 plant loader supports `plant_type: ctm`; PPO continues to use the same outer meter/queue, observations, rewards, and frozen policy profile sets.
- Bounded calibration: 64 candidates across plain and capacity-drop variants, including 16 train-only local refinements; a fixed round-stratified subset of up to 128 training trajectories; three train-ranked finalists per variant evaluated on the full validation split. Test trajectories are never opened by calibration. Reports identify the selected variant and retain all fitted parameters and source hashes.
- Adaptive runner supports three policy seeds, up to five rounds of 300,000 requested PPO steps, top-three checkpoint SUMO development evaluation, per-round recalibration, original normalization, and the existing patience-two stopping rule. A frozen-calibration ablation is available.
- Resume verifies source/config/input identity and completed artifacts; interruption recovery preserves logs. Foreign-runtime locks require an explicit recovery flag. Final reporting validates episode inventories and completion hashes. Budgets include all executed rounds, with actual SB3 step counts; unknown reused data-generation cost is not reported as zero.
- Notebook uses a source ZIP, separate Drive working directory, existing `m14_ramp60/data/round0`, checked foreground subprocesses, and persistent artifacts. No GitHub publication is needed.
- Fixed an existing Python 3.11 f-string parse error in the bundled paper-table exporter without changing its generated table text.

## Verification

- Final full M14 test suite: **114 passed** in 8.07 s, including real SUMO checks. Seven existing VecEnv render-mode warnings are non-failing.
- Independent adaptive orchestration test passed: two rounds across interruption/resume, correct best-policy selection, warm starts, development-only aggregation, original-store preservation, all-round budgets, and completed-run idempotence.
- Local smoke passed: synthetic train/validation calibration, 240 PPO timesteps, then one live SUMO 1.27.1 transfer episode. Artifacts: `m14/runs/ctm_validation/smoke_1790920945286824000/`. This is an integration check, not traffic-performance evidence.
- Repeated the same smoke from a freshly extracted source bundle outside the repository; passed, demonstrating the Colab ZIP is self-contained.
- Notebook code-cell syntax, CLI compatibility, safe extraction, source compilation, and diff whitespace checks passed.

## Delivery and remaining scientific work

- `colab/m14_ctm_ppo.ipynb` and `m14/docs/ctm_baseline.md`.
- Rebuild upload bundle: `.venv-traffic-rl/bin/python scripts/build_ctm_colab_bundle.py`.
- Bundle: `runs/ctm_delivery/m14_ctm_colab.zip`.
- Full calibration on the actual 60 km/h round-0 store and the three-seed Colab study remain user-run; no comparative CTM result is claimed.
- Modeling scope: interpolated interval-average cell densities approximate occupancy-derived SUMO detector density; ramp travel uses fixed free-flow delay; acceleration-lane effects are represented by a bottleneck rather than an explicit second lane. Legacy NPZ metadata verifies detector geometry/timing/road length but does not encode every historical scenario parameter; use the specified 60 km/h source store.

## 2026-10-01 — authorized Colab execution

- User requested execution in their logged-in Colab and authorized GPU use if needed.
- Created notebook: https://colab.research.google.com/drive/1h0UQ6o2l9-fKHbMNZoG3oCbD1hoa-lsw
- Connected a CPU runtime (2 cores, 12.67 GB RAM), mounted Drive, and verified the expected round-0 metadata/split exist.
- Source bundle uploaded through Colab's Files sidebar after its embedded upload widget failed. Cloud notebook sets `BUNDLE_PATH=/content/m14_ctm_colab.zip`; subsequent sessions reuse extracted Drive source.
- Source extraction completed at `2026-10-02T06:31:06.574116+00:00`; bundle SHA256 `dc0ad2ebd123068fa5d7fe273324c6daffd2ca02d27bf86dc572c4750ea05420`.
- Cloud parameter cell rejects a nonempty `SCENARIO_OVERLAY`. Initial scientific defaults remain unchanged (seeds 0/1/2, 5 rounds, 300000 steps per round, top-k 3).
- Dependency installation passed; SUMO and netconvert both report 1.27.1.
- Colab integration smoke passed in about one minute: 240 PPO steps, then one real SUMO development episode (32.5 seconds). Smoke artifacts are isolated under `m14/runs/ctm_smoke/smoke_1790922762456864144/`; they are not research results.
- Actual source split sizes: train 486, validation 105, test 101. Initial study-input hashing reads only training/validation NPZs. Drive's per-file latency dominates the initial verification (355/591 at approximately 3.6 minutes); no frozen test trajectories have been evaluated.
- Calibration started with the frozen defaults. Training and held-out evaluation are not yet verified complete.
- Colab runtime versions: Python 3.13.15, PyTorch 2.11.0+cpu, NumPy 2.1.3, Stable-Baselines3 2.9.0, Gymnasium 1.3.0, PyYAML 6.0.3, eclipse-sumo/traci/sumolib 1.27.1. Check these before resuming on another runtime: the driver freezes source/config/data identity but does not itself reject package-version drift.
- Initial real-data calibration passed: 7.3 minutes cell elapsed including initial file verification, 62.28 seconds fitting. Validation selected `plain` (capacity-drop fraction 0). Train/validation density relative L2: 0.41516/0.39762; exit-flow relative L2: 0.11510/0.11428. Validation density MAE 5.61177 veh/km, flow MAE 157.7983 veh/h. Test was not evaluated. These are causal-replay metrics, not policy-performance results.
- Training launched at `2026-10-02T06:42:08Z`, seed 0, round 1/5. Log: `MyDrive/m14_ctm_baseline/notebook_logs/20261002T064208350544Z_train.log`; detailed PPO log: `m14/runs/ctm_baseline/seed_0/ppo_r1/train.log`.
- Final SUMO evaluation/report cell and Drive export cell were queued after training. Their completion is pending; no final CTM-PPO result exists yet.
- Verified PPO reached 30720 timesteps / 4 rollout iterations, with 15 gradient updates and the first 24000-step development evaluation completed. Observed aggregate FPS 443 after updates. Training remains active; no policy-quality conclusion follows from this startup check.
- Proof of active Colab run: `runs/ctm_delivery/colab_launch/training_running.jpg`. Full-cap timing is provisionally about 8–10 hours using this PPO throughput plus the measured SUMO episode time, before uncertainty in later congestion/Drive overhead; early stopping can reduce it. Colab interruptions can require resume.

## 2026-10-02 — completed Colab run, verified saved notebook output

- Live read of the saved Colab notebook confirms all three policy seeds completed training, three rounds per seed (the configured cap was five), then final SUMO evaluation and report/export. Training cell elapsed 213.7 minutes; final evaluation cell elapsed 76.8 minutes.
- Verified all six evaluation completion lines: each of seeds 0, 1, and 2 has 90/90 test and 36/36 OOD episodes, totaling 378 final episodes.
- Completed report reads episode-level `tts_veh_h` and checks final policy/evaluation hashes and profile/seed inventories before aggregation. Reported TTS in vehicle-hours, mean and sample SD across the three policy seeds: **test 66.573 ± 2.017**, **OOD 87.683 ± 5.178**.
- Report completed around 04:32 Pacific on October 2. Export completed and the notebook is now disconnected after completion; it is not awaiting further training.
- Drive export: `MyDrive/m14_ctm_baseline/exports/m14_ctm_results_20261002T113237808350Z.zip` (1706.3 MB as reported by notebook). Summary files remain under `MyDrive/m14_ctm_baseline/m14/runs/ctm_baseline/summary.json` and `summary.md`.
- Evidence here is saved notebook outputs plus review of the bundled reporting implementation. The 1.7 GB export has not been downloaded locally, and no cross-method improvement claim has been made without checking matched source exports and scenario provenance.

## 2026-10-02 — raw artifact audit and Table II edit

- Retrieved a focused 37.7 MB audit archive through the logged-in Colab, with final raw JSONLs, completion/request markers, selected policy ZIPs, calibration manifests, development ledgers, and configurations. No training or evaluation was rerun.
- Local archive: `runs/ctm_delivery/table2_audit/m14_ctm_table2_audit.zip`; SHA256 `deff8ba7bd940d17f478424018fba2e09e1d37364565138d75fb11705d2e511e`. Extracted files are alongside it under `extracted/`. The full 1.7 GB checkpoint export remains on Drive.
- Verified all 378 final episodes against frozen profile/SUMO-seed inventories; complete status; raw JSONL, summary, selected-policy, and calibration-manifest hashes; and study source/config hashes against the current M14 files. Independent audit also found the scenario, demand, final profiles, SUMO environment, and PPO configs byte-identical to the original September 25 baseline export at `m14/runs/imports/drive_20260925/configs/`.
- All three policy seeds selected round 1 and `ctm_plain` with capacity-drop fraction zero. Each completed three rounds and 921600 actual PPO steps. Each development ledger contains 162 charged episodes (54 per round); adding 692 reused dataset episodes gives 854 per seed.
- Recomputed one-second queue statistics using `episode_queue_mean` and `episode_queue_max`, not the legacy control-step `max_queue` field. Across policy seeds, mean and sample SD: ID TTS **66.57 ± 2.02**, mean queue **27.88 ± 1.38**, maximum queue **65.75 ± 2.48**; OOD TTS **87.68 ± 5.18**, mean queue **24.80 ± 0.99**, maximum queue **62.92 ± 1.56**. TTS is in veh h; queues are in vehicles.
- Machine-readable audit: `runs/ctm_delivery/table2_audit/verified_table2.json`. Colab audit output screenshot: `runs/ctm_delivery/table2_audit/colab_table2_audit.jpg`.
- Added `Calibrated CTM-PPO` to `paper/root.tex` Table II with all six metrics and 854 SUMO episodes. Summed compute is `--`: the recorded CTM wall times omit reused data generation and do not use the table's summed per-episode runtime convention. The table note defines CTM, identifies the selected no-capacity-drop model, and explains costs.
- Verified the paper row matches the raw aggregation, has nine columns, and passes nested `git diff --check`. Local `pdflatex`/`latexmk` are unavailable, so PDF compilation/layout remain unverified. This requested edit is local and uncommitted; no Overleaf push was performed.

## 2026-10-02 — recover complete CTM compute accounting

- Corrected the premature missing-compute conclusion above. CTM calibration and PPO training were timed throughout; the CTM summary omitted reused data-generation cost, which is recoverable from the original export's `runs/ledger/m14_e0.jsonl` (404 episodes) and `m14_round0.jsonl` (288 episodes).
- Matched the full 692-episode multiset, including duplicate multiplicities, to each CTM fork's round-zero store entries using profile, SUMO seed, controller, return, and breakdown fields. The original and CTM requests also have the same dataset metadata SHA256. Original data-generation summed episode time: **11541.011337 s = 3.205836 h**. This cost is charged in full per method/seed under the existing Table II convention; it was not rerun for CTM.
- Initial CTM calibration: **62.337558 s**, physically run once. Three recalibrations per policy seed: mean **208.021741 s**. Three PPO rounds per seed: mean **2005.009062 s**, totaling 921600 actual PPO steps. All three seeds together used **686.402782 s** for initial calibration plus nine recalibrations, and **6015.027187 s** for PPO processes.
- Mean per-seed SUMO development time is **2035.146012 s elapsed** with two workers, or **3853.875311 s summed over episodes**. The latter matches the paper's convention. All 34 timing operations have completion records. Final evaluation is excluded, while all completed rounds and the final unused recalibration are charged.
- Reconstructed per-seed compute: **4.921224, 4.891338, 4.912650 h**; mean **4.908404 h**, sample SD **0.015389 h**. Updated Table II to **4.9 h** and replaced its missing-cost note with the accounting definition. This is summed recorded runtime, not end-to-end elapsed time or hardware-normalized compute.
- Reproducible component values, original ledger hashes, and paths: `runs/ctm_delivery/table2_audit/compute_accounting.json`. `verified_table2.json` now includes the recovered total. The earlier Colab screenshot records the initial incomplete accounting; it does not supersede this reconstruction.

## 2026-10-04 — why CTM-PPO transfers badly (local closed-loop diagnostic; 30 local SUMO reference episodes, no training)

Method: the audited calibration manifests (`runs/ctm_delivery/table2_audit/extracted/runs/ctm_baseline/{calibration,seed_0/ctm_r2}`), the seed-0 selected policy, and the DeepONet seed-0 round-5 ensemble (`m14/runs/imports/drive_20260925/runs/aggregation/m14_s0/ensemble_r5`) were rolled out in `SurrogateVecEnv` on the frozen val/test/OOD profile sets and compared with recorded SUMO episodes (`runs/eval/m14_paper_constant_extremes/constants_{test,ood}.jsonl`, `seed_0/{dev_r1,test,ood}.jsonl`). Compare episode **returns** (the PPO objective, includes the conservation backlog); the surrogate-side `tts_veh_h` metric omits backlog and is not comparable.

Episode return, mean over the 30 ID test profiles (OOD in parentheses):

| Policy | SUMO (60 km/h) | plain CTM (initial calibration) | capacity-drop CTM (round 2, seed 0) | DeepONet r5 |
|---|---|---|---|---|
| u = 0 | -258.7 (-261.7)¹ | -262.1 (-260.1) | -261.6 (-259.6) | -259.5 (-259.5) |
| u = 1 | **-95.7** (ID, seed 100, local rerun)² | -54.2 (-64.2) | -71.9 (-88.9) | -92.6 (-101.5) |
| u = 0.5 | n/a | -58.1 (-68.2) | -72.4 (-93.1) | -87.9 (-104.8) |
| CTM-PPO seed-0 policy | -75.4 (-93.8) | -63.5 (-72.7) | -69.8 (-95.8) | -62.9 (-76.0) |

Findings:
- ¹ u = 0 admits no ramp vehicles, so the 2026-09-16 local constant evaluation (120 km/h ramp network) is valid for it. ² SUMO u = 1 at the current 60 km/h scenario: local rerun on 2026-10-04 (`scripts`-free, `evaluate_on_profiles` with policy spec `u=1.0`, 30 ID test profiles, SUMO seed 100, ledger study `ctm_diag_const60_20261004`, purpose `eval_test`): return -95.7, TTS 80.84 veh h (paper three-seed value 82.09), served 1848 veh, breakdown rate 0.50. The older `runs/eval/m14_paper_constant_extremes` u = 1 records (-91.2 return, TTS 76.96) are from the 120 km/h ramp and must not be mixed with 60 km/h results. The first local rerun attempts hung because the driver script lacked a `__main__` guard under multiprocessing spawn; fixed before the successful run.
- The selected plain CTM has **no merge-induced capacity drop**: at 2000 + 800 veh/h with u = 1 its bottleneck discharges a steady 2257 veh/h, whereas SUMO serves about 1835–1887 vehicles per hour on the high-demand profiles. It therefore misses about 43 % of the no-metering cost (return -54.2 vs -95.7), while the DeepONet reports -92.6. Per profile under u = 1 (peak demand, SUMO return/served, plain CTM, drop CTM, DeepONet): p26 2998 vph: -342.8/1784, -172.2/2222, -246.4, -365.1; p09 2874: -285.7/1834, -150.4/2223, -197.8, -298.8; p03 2755: -344.7/1835, -155.0/2219, -231.8, -311.0; p22 3044: -223.1/1852, -97.8/2173, -148.6, -217.4. The plain CTM serves 2070–2220 vehicles where SUMO serves about 1780–1850, i.e. it has no breakdown at all; the DeepONet reproduces both the served count and the cost. In the CTM, not metering is near-optimal (val: constant u >= 0.7 gives -52.5), so metering can only add queue cost.
- The CTM-PPO policy is **under-converged in its own model**: its CTM val return (-59.9) is 7 veh h worse than constant u = 1 in the CTM. Its SUMO performance (test TTS 65–69) comes from the u = 0.3 action initialisation plus 240k–288k steps of slow drift (mean action 0.38–0.45); the model's optimum (no metering) would give TTS 77–82 in SUMO. This is consistent with the 1.7 M-step extension, where every seed's SUMO development score favoured the parent over the longer-trained candidates.
- The **aggregation loop hurt**: rounds 2–3 recalibrated to the default-threshold capacity-drop variant (fraction 0.15, on/off 40/25, carried from the "initial" proposal, not fitted), PPO exploited its hysteresis (CTM dev return -39 vs SUMO -73 to -88), and all three seeds fell back to round 1. DeepONet's loop moved SUMO dev from about -56 to -43 over 4–5 rounds. Effective comparison: one 307k-step round in a fixed plain CTM vs 4–5 refined rounds for the DeepONet, at similar SUMO-episode cost.
- Calibration cannot find the drop mechanism: 64 uniform-random candidates over 6–9 parameters, equal-weight density + flow relative L2 (density error 0.40 dominates), validation shortlist of 3 per variant. The capacity-drop finalist (candidate 59) overfit train (0.510) and lost on validation (0.548 vs 0.512) although 357 of the 692 round-0 trajectories contain breakdowns. Round-1 refits hit the search bounds (jam density 115, merge capacity 2400).
- Secondary structural mismatches: ramp priority 0.44 lets ramp vehicles wait in a latent CTM queue while SUMO's zipper always merges them; interpolated cell averages vs occupancy density; fixed free-flow ramp delay.

Assessment: the row is procedurally fair (same PPO, selection, frozen sets, budget) but scientifically weak as evidence for "learned surrogate beats a calibrated traffic-flow model", because a first-order CTM without capacity drop cannot represent why ramp metering helps. Recommended: (1) at minimum, report the CTM replay errors and this mechanism in the paper and label the arm as a first-order CTM without capacity drop; (2) preferably add a properly fitted capacity-drop CTM (or METANET / CTM + residual, M16 baseline 4) as a second physics arm, selecting the drop parameters on exit-flow error or on the known constant-u SUMO returns rather than the equal-weight replay score.

Side note: Table II's constant u = 1 (82.09 / 93.36) comes from the 60 km/h three-seed study (`m14/runs/study/mpc_three_seed_20260925/table2.md`); `_progress/m14_paper_constant_extremes.json` (76.96 / 88.24) is the earlier 120 km/h evaluation. Both are internally consistent; do not mix them.
