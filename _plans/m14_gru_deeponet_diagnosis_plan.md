# One-lane GRU-direct and DeepONet transfer analysis

Pair frozen policy outcomes by training seed, demand profile and traffic seed. Replay the same policies to measure the ramp, mainline and entry-wait contributions to total time. Check whether breakdowns, specific demand profiles or training seeds account for the difference. Compare held-out plant errors, including congested regimes, and distinguish observations about transferred policies from possible architectural explanations.

Evaluate the saved pre-aggregation GRU policies and pair them with the archived pre-aggregation DeepONet policies to check whether the ordering preceded SUMO-guided refinement. Use the ensemble that actually trained the selected round of each policy for a second prediction check on the final policy trajectories.
