# MPC plain-language refinement: progress

- Read the current edited document and verified the full remaining horizon,
  zero terminal weight, two action parameterizations, and Projected Adam code.
- Found that the solver paragraph still described the historical sigmoid
  parameterization and fixed 30 iterations.
- Rewrote the explanations in plain language while retaining the objective
  followed by constraints. Removed the unused unit scaling constant (equal to
  one in this experiment).
- Defined offered arrivals, departures, upstream waiting, and interval timing.
  Added the free-action and six-block parameterizations with the same full
  remaining horizon.
- Distinguished predicted remaining TTS from the reported SUMO TTS, including
  the different upstream-queue measurements and the fixed episode endpoint.
- Replaced the historical solver paragraph with current Projected Adam,
  action clipping, four starts, best tested plan, and computation budget.
- Final built-in LaTeX compilation and diff whitespace checks passed. Confirmed
  the historical horizon, sigmoid solver, and fixed 30-update claims are absent.

## Structure-only revision of current shortened note, 2026-10-09

- Read the user's current version afresh; did not restore removed solver,
  action-parameterization, or test-TTS discussions.
- Kept the optimization equations first, followed by objective explanation
  and grouped traffic constraints (ramp, mainline, vehicle accounting).
- Moved the existing soft-min definition next to the ramp release explanation.
- Renamed the prediction section to match its remaining content, separating
  episode/horizon settings from demand inputs. Renamed the final section
  `Rolling-horizon cycle` and retained its existing three steps.
- Equations and technical content are unchanged. Built-in LaTeX compilation
  succeeded and nested-repository diff whitespace checks passed. No push.
