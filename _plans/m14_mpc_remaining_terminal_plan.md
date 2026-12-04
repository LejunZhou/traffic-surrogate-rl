# Plan: full remaining episode with terminal cost

The user requested the full remaining episode plus terminal cost after the
zero-terminal-cost experiment completed. Use the existing coefficient 0.5.

## Matched development comparison

- Horizon at decision k: 120-k steps, ending at the episode boundary.
- Terminal penalty: 0.5 * dt_hours * (predicted final ramp queue + predicted
  final upstream backlog), divided by the existing TTS scale. No added terminal
  mainline occupancy penalty or learned value function.
- Solvers: projected Adam, L-BFGS-B, CEM; free actions and six blocks for each.
- Reuse ensemble seed 0, development profiles 17/8/2 and SUMO seeds
  10017/10008/10002, with all previous environment/model settings unchanged.
- Same four starting candidates, one-second soft solve budget, single CPU
  thread, serial execution, solver seed 20261008. Total: 18 SUMO episodes.
- Compare paired TTS and latency against the full-remaining/zero-terminal run
  to isolate terminal-weight choice. Also compare against H60/terminal-0.5
  to assess horizon choice at the same terminal weight. For six blocks, horizon
  changes also change block duration; acknowledge that restriction.

## Validation and execution

Archive the completed zero-terminal runner sources against their manifest
hashes. Verify original-objective parity, shrinking horizon, gradient accuracy,
and that the cost difference at fixed actions is exactly the terminal penalty.
Launch after successful checks; keep per-episode results, manifests, optimizer
traces, source/model hashes, status, and a process-scoped idle-sleep guard.

Artifacts: `m14/runs/study/mpc_remaining_terminal_20261009/pilot_s0/`.
These are three-profile, one-ensemble development results, not final paper
results or evidence of statistical superiority.
