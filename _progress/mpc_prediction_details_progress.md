# MPC prediction details: progress

- Verified the current evaluation uses horizon 120-k with 30-second intervals.
- Replaced the old 10-minute horizon with the full remaining episode H=K-k.
- Explained the fixed episode endpoint, known-demand assumption, and the
  final constant-demand period without claiming guaranteed vehicle clearance.
- Retained the existing smoothing and surrogate-correction equations.
- Built-in LaTeX compilation succeeded on 2026-10-09.
