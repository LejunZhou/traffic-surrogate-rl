# Progress: Colab throughput check

Completed 2026-10-09. Plan: `_plans/m14_mpc_colab_timing_plan.md`.

## Measured comparison

Same CPU controller, seed-0 model, saved validation profile 17 states at steps 0, 20 and 40; zero terminal cost. Each row averages three fixed-10-update solves. H120 is clipped to the remaining episode.

| Nominal horizon | Actions | Local fixed-10 seconds | Colab fixed-10 seconds | Colab/local |
|---|---|---:|---:|---:|
| 120 | free | 0.826 | 4.498 | 5.45 |
| 120 | blocks6 | 0.837 | 4.736 | 5.66 |
| 60 | free | 0.512 | 2.771 | 5.41 |
| 60 | blocks6 | 0.528 | 2.567 | 4.86 |

Local: Apple M5, one Torch thread, Python 3.11.16 / Torch 2.13.0 / NumPy 2.4.6 / SciPy 1.17.1 / SUMO 1.27.1. Three full-test workers were also active during this brief timing probe. This temporary shared CPU load may affect iteration counts under their wall-clock budget.

Colab: Intel Xeon 2.20 GHz, two available logical CPUs, one Torch thread, Python 3.13.16 / Torch 2.11.0+cpu / NumPy 2.1.3 / SciPy 1.16.3 / SUMO 1.27.1. CPU runtime; no GPU was tested. Software versions differ, so this compares the available execution environments, not hardware in isolation.

Raw reports: `local_results.json` and `colab_results.json` in `_progress/m14_mpc_colab_timing/`. Both have status complete and 24 completed solves. Colab report downloaded through its notebook UI.

Notebook: https://colab.research.google.com/drive/1Ji2R6u6xt0fAEwnz3YNkHXoVVJPE5ZwA?authuser=1

## Decision

Keep the current three-worker full evaluation running locally. The unchanged CPU code is slower on the allocated Colab CPU. With the existing one-second optimization budget per action, faster hardware mainly permits more Adam updates, rather than shortening the episode proportionally. A GPU implementation would require explicit device/batching work and separate correctness and timing validation; it has not been implemented or benchmarked.

The full-test runner, frozen manifest, model files, and local dependencies were not changed. At the last status check (08:21 UTC), 60/756 episodes were complete, all three workers active. No final performance claim is made from the timing probe.

## v6e host follow-up

User requested accelerator hosts on 2026-10-09. Colab exposes v6e-1 TPU, v5e-1 TPU, A100/L4/T4/G4 GPUs; H100 is disabled in this account UI. Created a separate private copy named `m14_mpc_v6e_host_timing.ipynb` and selected v6e-1 TPU before connecting. Colab is currently allocating the runtime; dependency setup is queued. The existing CPU runtime and downloaded results are preserved.

Notebook: https://colab.research.google.com/drive/1U6x6qY69tr7om8-mgghlzxXxijOQr8wi?authuser=1

Planned follow-up: unchanged 24-solve timing probe, then bounded concurrent processes using `colab/mpc_host_parallel_probe.py`; record CPU affinity, quota, RAM, throttling, versions and selected accelerator. This measures the host CPU, not TPU execution. More than three full-evaluation workers would require explicit job sharding and a separate manifest because the current runner assigns one worker per ensemble and embeds local paths.

## A100 host result (2026-10-09)

Completed the same 24-solve probe and bounded 3- and 8-process probes, all on CPU. Downloaded the complete raw archive from Colab Files after its output-frame download failed; raw files are preserved in `_progress/m14_mpc_colab_timing/a100/`.

Notebook: https://colab.research.google.com/drive/1AC8coTJM0ae_1w3o8ZWWAQlVy0JlbdmA?authuser=1

Allocated hardware: A100-SXM4-40GB; host Intel Xeon 2.20 GHz, 12 available logical CPUs, about 83.47 GiB RAM. Reported cgroup quota is unlimited and captured counters show no throttling. Python 3.13.15 / Torch 2.11.0+cu130; solver stays on CPU with one thread per worker.

| H | Controls | Single worker, fixed 10 updates (s) | Updates in 1 s |
|---|---|---:|---:|
| 120 | free | 4.047 | 3.00 |
| 120 | blocks6 | 4.062 | 3.00 |
| 60 | free | 2.355 | 5.00 |
| 60 | blocks6 | 2.362 | 5.00 |

Concurrent probes use only k=0 states, H120/H60, free/six blocks, and are therefore not directly comparable with the above three-state mean. Each process completes eight solves plus warmups and startup.

| Workers | Probe wall time (s) | H120 free / blocks6 fixed-10 mean (s) | H120 free / blocks6 updates per 1 s |
|---|---:|---:|---:|
| 3 | 26.64 | 5.072 / 5.080 | 2.00 / 2.00 |
| 8 | 37.19 | 7.161 / 7.078 | 1.88 / 2.00 |

The user was correct that accelerator hosts can provide more CPU resources: 12 threads here versus 2 on the ordinary CPU runtime. These cores support concurrent work, but per-worker optimization remains slower than local Apple M5. At k=0 local fixed-10 solves were about 0.984/0.965 s and the one-second runs reached 11 updates; eight A100-host workers reached about 2 updates. Fixed wall-clock budgets make this a change in optimization effort and possible actions, so no results were pooled with the local evaluation.

v6e-1 TPU was selected in a separate notebook, but allocation remained pending after one page reload/reconnect and an extended wait. No TPU-host timing has completed. Its copied CPU outputs are previous-run outputs, not TPU evidence. Dependency setup is queued. Local full evaluation is still active: 87/756 at 08:39 UTC, all three seeds running.

Decision: retain the local evaluation. The completed A100 probe tests the requested host-CPU hypothesis, not GPU execution; the v6e host remains unmeasured. More parallel evaluation jobs would need explicit sharding and a separate host-specific manifest. No frozen evaluation source, checkpoint, or local dependency was changed.

## v6e connected and probe launched (2026-10-09T08:54:52.917121+00:00)

The queued v6e runtime connected with 172.95 GiB host RAM. Its dependency setup completed (Torch 2.9.0+cpu), both benchmark files were uploaded, and all 46 bundle hashes verified. Launched the unchanged 24-solve CPU probe, followed by three- and up-to-twelve-worker bounded probes. The final notebook cell writes `mpc_v6e_host_results.zip` for direct download from Files. Local full evaluation continues independently.

## Completed v6e host benchmark

Raw single and parallel reports downloaded to `_progress/m14_mpc_colab_timing/v6e/`. The host is AMD EPYC 9B14 with 44 available logical CPUs and about 173 GiB RAM. Calculations used CPU only; runtime UI confirmed v6e1 TPU, so absence of nvidia-smi is not absence of the selected TPU.

| H | Controls | Single-worker 10 updates (s) | Updates/1s |
|---|---|---:|---:|
| 120 | free | 2.118 | 5.67 |
| 120 | blocks6 | 2.104 | 5.67 |
| 60 | free | 1.190 | 9.00 |
| 60 | blocks6 | 1.190 | 9.00 |

Parallel k=0 probes: 3 workers completed in 15.30 s; 12 workers in 17.30 s. H120 free/blocks6 fixed-10 means with 12 workers were 2.898/2.905 s, reaching 4 updates each within the soft one-second budget. More cores permit more simultaneous work even though per-worker solves remain slower than local. This is strong evidence for evaluating on a separate sharded cloud run, not a guarantee of full SUMO throughput.

Preparing the authorized full comparison in a new cloud run using `_plans/m14_mpc_colab_test_plan.md`; preserve the local run and do not mix results across hardware. Same one-second solver budget and model settings; environment versions are recorded separately.
