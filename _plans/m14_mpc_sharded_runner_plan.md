# Portable sharded MPC evaluation launcher

Implement a separate cloud launcher for the already frozen 756-job Projected Adam test comparison. Preserve all original solver code, local results, checkpoints, job identities, and zero-terminal full-remaining-horizon settings. Partition each ensemble's jobs deterministically across four workers, for twelve workers total. Give the cloud run its own fingerprint and hardware/software provenance; never import local episode results.

Reuse the original episode worker and summarizer. Validate dependency hashes, configuration portability, shard coverage, completed artifacts, and run fingerprints. Save atomic worker/supervisor status, logs, elapsed times, and resumable episode artifacts. Only compile and run pure partition/manifest tests locally; do not launch any evaluation from this implementation task.
