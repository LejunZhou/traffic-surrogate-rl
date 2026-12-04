# Plan: full remaining episode with zero terminal cost

User requested this experiment after the solver/parameterization pilot.

## Fixed protocol

- Reuse ensemble seed 0 and validation profiles 17, 8, 2 with SUMO seeds
  10017, 10008, 10002. No final test profiles enter selection.
- At decision k use H = 120 - k, ending exactly at the episode boundary.
  Set terminal_weight = 0.0. Continue applying just the first 30-second action
  before observing and replanning.
- Compare projected Adam, L-BFGS-B, and CEM, each with independent actions or
  six constant blocks. This is six configurations and 18 development episodes.
- Keep the existing surrogate, demand information, state correction, initial
  candidates, one-second soft solve budget, and one CPU thread unchanged.
- Reference the completed H60/terminal-0.5 pilot on the identical profiles.
  This changes horizon and terminal weight jointly, not a pure horizon ablation.
  Six fixed blocks also change their duration with remaining horizon.

## Verification and artifacts

Verify parity with the original objective at k=0/20/118, confirm that zero
terminal weight gives exactly the running-cost sum, check gradients and
feasibility, and then launch serially for comparable latency measurements.
Preserve manifests, source/checkpoint hashes, per-decision states/plans,
optimization traces, episode outputs, timing, and status. Prevent idle sleep
with a process-scoped guard. Existing pilot runner sources are archived in
its output folder before the runner extension.

Artifacts: `m14/runs/study/mpc_remaining_zero_20261009/pilot_s0/`.
Analyze paired profile TTS and solve time against the H60 results. This remains
a limited development pilot; no paper table is updated from these results alone.
