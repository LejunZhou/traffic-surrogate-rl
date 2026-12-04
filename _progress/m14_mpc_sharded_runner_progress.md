# Portable sharded MPC evaluation launcher progress

- Inspected the frozen local manifest, original runner, resource path handling, and summarizer.
- Added `m14/scripts/mpc_diag/run_sharded_test_comparison.py`, a separate wrapper around the unchanged original episode worker. Twelve disjoint shards cover all 756 jobs; each has 63 episodes (45 ID and 18 OOD, with 31/32 episodes per variant). Original order is retained within every shard.
- Cloud `prepare` validates all original source/checkpoint hashes and recorded configurations, then calls the original development preflight on all three ensembles and both variants under `out/preflight`. These checks execute only when the launcher is used on the cloud; no local solves were run during implementation.
- Cloud preparation freezes its own fingerprint, wrapper/request-marker hashes, software/hardware identity, source snapshot, six preflight checks, and shard assignments. Existing local results cannot be imported into this output. Resume rejects altered sources, settings, runtime identity, or result fingerprints.
- The original worker receives a validated job view for one shard and retains the full cloud fingerprint when serializing results. Per-shard lock/status/log files are separate; a relative `episodes` symlink points to the shared cloud episode directory. The supervisor prints compact progress every 30 seconds and runs the original final summarizer.
- Verification: nine pure tests passed in 0.064 seconds, including exact coverage/balance, manifest tamper rejection, portable configuration preservation, preflight completeness, and retained master fingerprint in the worker adapter. Python compilation passed. Numerical imports/controller solves were excluded from these tests.
- No existing experiment code, local results, or paper files modified. No evaluation launched by this implementation task. Independent read-only review passed: exact shard coverage/balance, cloud fingerprint propagation, locks, path portability, source and preflight guards, runtime identity, and unchanged solver settings. Frozen wrapper SHA-256: `7866b1e1b87b5904e568c53ca85187c37dbf323ad87ae7b002ede373f9fc351b`.

## Usage in the prepared Colab checkout

```sh
python -u m14/scripts/mpc_diag/run_sharded_test_comparison.py prepare --source-manifest colab/mpc_source_test_manifest.json --workers 12 --out m14/runs/study/mpc_projected_adam_colab_v6e_20261009
python -u m14/scripts/mpc_diag/run_sharded_test_comparison.py run --out m14/runs/study/mpc_projected_adam_colab_v6e_20261009
```

Bundle requirements: every original manifest dependency, unchanged original runner/summarizer, this wrapper, the original source manifest, and three recorded `mpc_s{0,1,2}_test.request.json` resource markers. The companion bundle task handles packaging and notebook execution. A runtime change requires a separate output directory; exported evidence ZIPs may require recreating shard symlinks before resuming.
