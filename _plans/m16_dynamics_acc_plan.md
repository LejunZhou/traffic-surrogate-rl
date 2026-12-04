# MLP, FNO and CTM on the ACC varied-profile study

Use the archived 60 km/h ramp, 19 detectors, 120 control intervals, original profile files and 692 round-zero episodes. The shared model split has 486 training, 105 validation and 101 test trajectories. Use the existing three-seed DeepONet, GRU-direct and calibrated CTM policies as references. Recompute their scores from recorded SUMO episodes.

## Surrogates

- The residual one-step MLP has three 256-unit GELU layers. It receives the previous density field and exit flow, current mainline and admitted ramp flows, and interval-start time.
- The one-dimensional FNO uses the same information. Boundary injection channels identify the first and merge stations. Lift to 12 channels, apply two Fourier layers with six modes, pointwise skip paths and five padded stations, then decode the density field and downstream flow. This experiments with spatial mixing on a single fixed grid.
- The hybrid CTM retains the archived round-zero calibrated finite-volume parameters, ramp travel delay and merge priorities. A sigmoid reduces discharge at the throat by up to 45%, conditioned on approach density, current mainline demand and admitted ramp flow. A zero amplitude recovers the original round-zero calibrated CTM. The original calibrated CTM-PPO paper row remains a separate comparator.

## Estimation and transfer

Fit five bootstrap members per method. For the MLP and FNO, sample 16 one-step transitions per training trajectory per epoch in batches of 16 trajectories. Train for 300 epochs initially and 20 in each aggregation round. Apply the original density normalization, upstream shock-band weight and normalized exit-flow loss. Each validation trajectory starts on an empty road. Recursively feed back predictions, clipping to the environment bounds of 143 veh/km and 3,000 veh/h. Select by the sum of full-rollout density and exit-flow relative L2 on model validation.

The hybrid fits five coefficients by bounded derivative-free search. Each of eight generations evaluates 16 candidates on 32 bootstrapped training trajectories. Fine-tuning uses four generations initialized at the previous checkpoint and includes new on-policy training files. Each generation's training winner is eligible for validation selection. The six original calibrated traffic parameters stay fixed. Charge their initial fit time once per policy seed.

Run the archived aggregation driver with 300,000 requested PPO steps per round and seeds 0–2. Evaluate three candidate checkpoints on 18 development episodes per round, charging all 54 episodes. Apply the original two-round stopping rule and five-round cap. Score each selected policy on the frozen 30 ID and 12 OOD profiles, each with three traffic seeds. Pair episodes by profile set, profile index and SUMO seed, and report TTS in vehicle-hours with sample SD over policy seeds. Compute the study's paired hierarchical-bootstrap intervals against the same-host DeepONet replay. The final model-accuracy table uses the last fine-tuned ensemble of each seed on the common 101 held-out trajectories.

The archived fit manifests show that fine-tuning replayed 486 initial bootstrap draws and the latest 54 development trajectories per round. The store keeps every round, and weights carry training history forward. The trainer maps repeated development basenames to the most recent round. Reproduce that behavior for all three alternatives and verify the list used by every fit. As a sensitivity analysis, also bootstrap policy seeds and shared profile identities, retaining each profile's three traffic seeds together.

## Reproduction

The reusable entry point is `m14/scripts/run_dynamics_baseline.py {mlp,fno,ctm_residual} --stage all`, using the same stage arguments as the GRU experiment. For this specific ACC experiment, [the run script](../m14/runs/dynamics_acc_20261126/run.sh) binds the archived study configuration and dataset. [The input verifier](../m14/runs/dynamics_acc_20261126/verify_inputs.py) checks their identity and reproduces three paper reference scores. [The final audit](../m14/scripts/audit_dynamics_baselines.py) checks checkpoint identities, validation selection, bootstrap and fine-tune file lists, common held-out episodes, and paired summaries. Each method writes a report, a paper-format LaTeX row and episode-level JSONLs into its own study folder.
