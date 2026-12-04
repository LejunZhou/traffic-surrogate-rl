# GRU-direct on the ACC varied-profile benchmark

Use the original 60 km/h ramp, empty road, 90-second reward mask, archived stochastic demand profiles and SUMO 1.27.1. Use the original 692 round-zero trajectories and shared training, validation and model-test split. Check the source files and original SUMO evaluation records against archived metadata and the published TTS.

Add interval-start time k/120 to the GRU-direct MLP decoder. Keep the same two-channel GRU, five bootstrap members, density/flow targets, analytic queue, PPO settings, aggregation budget, checkpoint selection and early stopping as the ACC study. Use policy seeds 0, 1 and 2. Freeze the protocol before the first training job. Run in an isolated copy on the local Apple M5.

Evaluate each chosen policy in SUMO on the 90 original ID and 36 original OOD profile/traffic-seed pairs. Report raw per-seed TTS, paired percentage reductions and hierarchical bootstrap intervals as in M14. Report replay accuracy, missed breakdown, simulator episode cost and hardware-specific timing. The primary comparator is DeepONet-PPO. PI-ALINEA and direct SUMO-PPO are reference rows.
