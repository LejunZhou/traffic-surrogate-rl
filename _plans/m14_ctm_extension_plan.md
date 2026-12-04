# CTM-PPO additional-budget study

User authorized about one additional hour of PPO training for each of seeds 0, 1, 2, continuing in the logged-in Colab.

- Preserve the completed CTM baseline, its evaluation artifacts, and the paper table.
- Freeze a separate continuation study before execution: initially 1,700,000 additional requested PPO steps per seed, estimated at about one hour from the measured 33.42 minutes per 921600 steps. If completed PPO process time is below 3600 seconds, continue from the segment's final policy in 240000-step top-up segments until the recorded successful PPO duration reaches one hour. Finish the current segment, record actual steps/time, and retain all segments for checkpoint ranking. This is a minimum approximate time budget, not a hard one-hour cutoff; stop for inspection if 20 segments unexpectedly fail to reach it.
- Warm-start each development-selected policy with its matched calibrated CTM fixed. Keep architecture, optimizer settings, observations, rewards, normalization, and policy development profiles unchanged. Do not add further CTM recalibration in this PPO-only continuation.
- Rank new checkpoints on CTM development performance; evaluate the top three and the original selected policy on the same 18 SUMO development profiles. Select on development return with the existing catastrophic-episode feasibility rule.
- Evaluate the selected policies on the frozen ID/OOD sets only after selection. This is a disclosed additional-budget experiment requested after viewing the original results, not a new untouched test set or a guarantee of improvement.
- Charge the original per-seed cost plus additional PPO process durations and summed SUMO development episode times; exclude final evaluation. Keep original and extended results separate.
- Verify the continuation and result-selection paths locally, then deploy the additional script to Drive, verify matching runtime dependencies, launch the bounded foreground Colab pipeline, and confirm PPO updates are progressing.

## Parallel runtime amendment (2026-10-02)
User explicitly requested three separate Colab runtimes. Keep the frozen extension
implementation, hyperparameters, checkpoint selection, and evaluation unchanged.
A separate worker launcher owns one seed and executes only that seed's training,
development selection, final evaluation, and report. Seed 0 keeps its original
output/request and resumes its saved checkpoint; seeds 1 and 2 use sibling outputs
`ctm_ppo_extended_1700k_s1` and `ctm_ppo_extended_1700k_s2`. Each output has its own
lock, timing journal, and worker ownership manifest. Aggregate the three verified
per-seed reports only after all three finish; do not interpret a single-worker
report as a three-seed aggregate.

Seed 0's deliberate interruption is charged separately, with an explicitly
recorded conservative duration bound (597.8795 s, lower bound 570.0065 s).
Successful resumed segments still must total at least 3600 s, so seed 0 receives
some additional training beyond the nominal extra hour. Resume retains policy and
optimizer checkpoints but restarts the environment/RNG stream; it is not bitwise
identical to uninterrupted training. This amendment changes orchestration only,
not the parent baseline or final-data selection rules.

## Extended-only reporting (2026-10-02)
At the user's explicit request, report longer-trained policies themselves. Exclude
parent candidates and apply the existing SUMO-development selection rule to the
three extended candidates per seed. Freeze these choices before final evaluation.
This is a post-hoc extended-only comparison after the parent-inclusive study;
retain both results separately. Evaluate 90 ID and 36 OOD episodes per seed in
`runs/ctm_extended_only_s{seed}`. Final evaluation cost is excluded from training
cost. Do not update the paper with development-only or incomplete final numbers.
