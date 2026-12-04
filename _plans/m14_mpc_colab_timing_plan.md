# Plan: check Colab throughput for MPC evaluation

The user questioned the local launch because Colab may be faster. Keep the
authorized local evaluation running while measuring the unchanged CPU solver
on Colab. Do not mix hardware or alter the frozen evaluation silently.

- Package only the necessary MPC code, configuration, seed-0 ensemble, and
  development states into a private self-contained timing notebook.
- Measure fixed-iteration solves (10 updates) at H120/H60 with free/six-block
  controls on three saved development states; also record the current one-second
  budget's solve time and update count on the same states.
- Record CPU quota/affinity, GPU availability, software versions, and threads.
  The current controller is CPU-only; selecting a GPU alone does not accelerate
  it. A GPU port would be a separate validated implementation change.
- Compare with the same local timing script, identifying the concurrent local
  evaluation load. A fixed one-second budget mainly turns faster hardware into
  more updates, not proportionally shorter episodes. More parallel episodes can
  reduce end-to-end runtime if sufficient independent CPU resources exist.
- Decide based on measured throughput; no completed evaluation evidence is
  overwritten or pooled across changed protocols.

## Accelerator-host follow-up (2026-10-09)

The user requested a v6 TPU or GPU runtime because its host CPU may be stronger.
Try the available v6e-1 TPU runtime first, rerun the same 24-solve CPU probe,
record host CPU count and software, and retain the previous reports. If the host
offers better throughput, check several concurrent independent probe processes
before recommending a separate evaluation run. Accelerator selection alone is
not evidence of accelerator execution or host performance. Keep the current
local evaluation active while measuring.
