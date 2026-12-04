# Calibrated CTM-PPO baseline

This workflow trains PPO in a calibrated cell transmission model (CTM), selects
the policy on SUMO development profiles, and evaluates the selected policy in
SUMO on the frozen test and OOD sets. It is a new comparison experiment for the
M14 **60 km/h ramp** setting, not a bundled result or a reproduction of the
historical 120 km/h ramp runs.

The model configuration is `configs/ctm.yaml`; the driver is
`scripts/run_ctm_baseline.py`. Use `--help` for the current command contract.
The CTM shares M14's PPO observation/action handling, analytic ramp queue, TTS
reward and training-data normalization. It substitutes the traffic plant that
predicts detector density and exit flow.

## Run on Google Colab

Open `colab/m14_ctm_ppo.ipynb` in Colab and select a CPU runtime. The notebook
uses the supplied `m14_ctm_colab.zip` source bundle, so the new implementation
does not need to be pushed to GitHub. Upload that bundle when prompted by the
setup cell, or set `BUNDLE_PATH` to its existing path on Drive.

The default paths deliberately separate the studies:

| Purpose | Default path |
| --- | --- |
| Read existing round-0 trajectories | `/content/drive/MyDrive/m14_ramp60/data/round0` |
| New source and persistent results | `/content/drive/MyDrive/m14_ctm_baseline` |
| Extracted standalone project | `/content/drive/MyDrive/m14_ctm_baseline/m14` |
| Research outputs | `/content/drive/MyDrive/m14_ctm_baseline/m14/runs/ctm_baseline` |
| Smoke outputs | `/content/drive/MyDrive/m14_ctm_baseline/m14/runs/ctm_smoke` |

The bundle must contain an `m14/` directory with the driver, source and
configuration; an optional `colab/` directory is accepted. Extraction rejects
absolute paths, traversal, links, special files and duplicate paths. It only
creates a fresh study directory. On subsequent sessions it reuses that source
copy, records the bundle hash, and refuses to silently replace an unrelated
existing directory. Keep the original bundle for reproducibility.

Run cells in order: parameters, Drive/source setup, installation, experiment
settings, optional smoke, calibration, training, final evaluation/report, then
export. Every subprocess has its exit status checked. Driver messages stream
into the notebook and persist under `notebook_logs/`; detailed PPO updates are
saved to `seed_N/ppo_rN/train.log`. A failed or interrupted stage
stops its cell; there is no background watchdog or automatic retry loop.

The dependency setup installs the local project's `sumo` extra and verifies
`eclipse-sumo`, `traci` and `sumolib` at **1.27.1**, then checks the actual SUMO
and netconvert executables. CPU PPO and SUMO are sufficient. A GPU is not
required, and allocating one does not accelerate the SUMO subprocesses.
The notebook records the actual Python and package versions on each session.

## Budgets and stages

The defaults are policy seeds 0, 1 and 2, up to five rounds, 300,000 PPO
timesteps per round, and three candidate checkpoints per round for SUMO
development selection. The maximum requested PPO budget is therefore
1.5 million timesteps per seed before early stopping. PPO can finish at a
complete rollout-batch boundary; report recorded actual timesteps.

The driver uses the M14 development-based early-stopping rule: patience two,
with the configured minimum improvement. Consequently, equal maximum budgets
do not imply equal realized training effort or equal SUMO episode counts.
The initial trajectory store is shared input; each seed's additional
development/aggregation traffic and compute must still be accounted for.

Run commands from the extracted `m14/` directory. A local example is:

```bash
python -m pip install -e ".[sumo]"
python run.py check
python scripts/run_ctm_baseline.py --help

python scripts/run_ctm_baseline.py --stage calibrate \
  --store /path/to/existing/m14_ramp60/data/round0 \
  --out runs/ctm_baseline --ctm-config configs/ctm.yaml \
  --seeds 0 1 2 --workers 4 --torch-threads 2 \
  --steps 300000 --rounds 5 --top-k 3 --resume

python scripts/run_ctm_baseline.py --stage train \
  --store /path/to/existing/m14_ramp60/data/round0 \
  --out runs/ctm_baseline --ctm-config configs/ctm.yaml \
  --seeds 0 1 2 --workers 4 --torch-threads 2 \
  --steps 300000 --rounds 5 --top-k 3 --resume

python scripts/run_ctm_baseline.py --stage evaluate \
  --store /path/to/existing/m14_ramp60/data/round0 \
  --out runs/ctm_baseline --ctm-config configs/ctm.yaml \
  --seeds 0 1 2 --workers 4 --torch-threads 2 \
  --steps 300000 --rounds 5 --top-k 3 --resume

python scripts/run_ctm_baseline.py --stage report \
  --store /path/to/existing/m14_ramp60/data/round0 \
  --out runs/ctm_baseline --ctm-config configs/ctm.yaml \
  --seeds 0 1 2 --workers 4 --torch-threads 2 \
  --steps 300000 --rounds 5 --top-k 3 --resume
```

`--stage all` runs calibration, training, evaluation and reporting in that
order. The notebook keeps these stages separate so calibration and development
selection can be inspected before running held-out evaluation. `--stage smoke`
exercises a tiny integration workflow; send it to a separate `--out` directory.
Smoke scores are not research evidence and must not enter the comparison table.

After calibration, inspect `calibration/calibration.json`, `train_replay.json`
and `val_replay.json` before running the full training budget. They expose the
selected parameters, candidate and trajectory limits, replay errors and
normalization provenance. A bounded calibration search is not a globally
optimal fit; report the selected search budget alongside the CTM results.

Key outputs inside `--out` are `calibration/manifest.json`,
`seed_N/rounds.json`, `seed_N/policy.zip`, `seed_N/test.jsonl`,
`seed_N/ood.jsonl`, and `summary.json` / `summary.md`. The round records preserve
the selected checkpoint and development return. Detailed SUMO episode ledgers
are stored under the separate new project's `runs/ledger/` and are included in
the notebook's results export.

## Resume after a Colab interruption

Rerun setup cells with the same `WORK`, `STORE`, source and scientific
parameters. Keep `RESUME=True`, then rerun the interrupted stage. Completed
rounds are reused and interrupted PPO continues from compatible saved
checkpoints under the driver's resume rules. A notebook or runtime loss can
discard unsaved work. Resume is not a guarantee of bitwise-identical stochastic
training or zero repeated simulator calls.

If the driver reports a lock from another Colab runtime, confirm the previous
runtime/driver has stopped before setting notebook `RECOVER_LOCK=True` (CLI:
`--recover-lock`). The old lock is preserved for inspection. Reset the flag to
false after recovery. Never override a lock while another runtime is still
writing to the same study; a lost browser connection alone does not prove the
old runtime has stopped. A stale lock from a dead process on the same host can
be recovered automatically.

Do not replace source files, change capacity-drop settings or alter budgets
inside a running study. Use a fresh `WORK` for a changed experiment. The
notebook records its scientific settings and refuses incompatible changes;
the driver performs its own artifact compatibility checks. The SUMO worker
count may be changed between sessions; keep the torch thread count fixed
because it is part of the driver's recorded request. Preserve partial
artifacts and logs if a resume check fails.

## What the comparison establishes

This experiment tests whether a calibrated macroscopic plant can replace the
learned plant for PPO training under the selected scenario and data budget.
It does not by itself isolate the DeepONet architecture, and it does not make
CTM a microscopic traffic model. CTM cell density and SUMO's occupancy-based
detector estimate are different observation constructions; calibration error
includes that mismatch as well as traffic-model error.

The ramp uses a fixed free-flow travel delay followed by a receiving-limited
merge reservoir. The acceleration-lane end is represented by a bottleneck,
not an explicit second lane or microscopic acceleration model. Legacy rollout
metadata verifies road length, detector positions and timing, but not every
historical scenario setting; use the 60 km/h `m14_ramp60` source store.

If the selected configuration enables a calibrated capacity-drop mechanism,
label the arm **CTM with calibrated capacity drop + PPO** and report that
mechanism and the fitted parameters. It is an extension of a first-order
CTM/LWR baseline. A plain CTM arm, with that mechanism disabled, is a distinct
experiment that needs its own calibration, validation and output directory.
Do not combine the two versions or rename the extended version as plain LWR.

The three kinds of data have different roles:

1. **Model training and validation trajectories:** fit and select CTM
   calibration parameters; freeze the designated holdout splits.
2. **Policy development profiles:** rank PPO checkpoints/rounds in SUMO and
   gather additional training trajectories for recalibration. These profiles
   are reused during development and are not untouched final tests.
3. **Final test/ID and OOD profiles:** evaluate the selected policy in SUMO.
   Do not select checkpoints, capacity-drop variants or hyperparameters using
   these outcomes while still calling them an untouched final evaluation.

For the paper, compare the final SUMO episode-level `tts_veh_h`, completed
trips and any other directly recorded metrics on matched demand profiles and
SUMO seeds. Report mean and sample SD across independent policy seeds, plus
paired comparisons when justified. Training return is not interchangeable with
full-episode TTS. Prediction accuracy alone does not establish policy quality;
also report density/exit-flow errors and the surrogate-to-SUMO performance gap.

Count calibration time, CTM PPO training time, SUMO development evaluations,
aggregation rollouts and final evaluations. Shared initial data collection
cost should be stated separately. Report measured elapsed wall time separately
from sums of worker/process times. Default budget matching is a ceiling;
include actual rounds, steps, SUMO episodes and seed counts when comparing to
DeepONet-PPO or direct SUMO-PPO.

The export cell saves run artifacts, checkpoints, stage logs, runtime versions,
source-bundle provenance and source/config files in `WORK/exports/`. The
external round-0 store is not duplicated into the results ZIP. Preserve its
identity and original split files together with the experiment artifacts.
