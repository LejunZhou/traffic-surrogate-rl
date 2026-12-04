#!/usr/bin/env bash
# Start a fresh busier-ramp M15 experiment, or resume in its original directory.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 || (${2:-} != "" && ${2:-} != "--resume") ]]; then
    echo "Usage: $0 DIRECTORY [--resume]" >&2
    exit 2
fi
source_dir="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$source_dir/../../.." && pwd)"
python="${M15_PYTHON:-$repo/.venv-traffic-rl/bin/python}"
python_dir="$(cd "$(dirname "$(command -v "$python")")" && pwd)"
python="$python_dir/$(basename "$python")"
export PATH="$python_dir:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 M14_TORCH_THREADS=1
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
unset SCENARIO_OVERLAY
if [[ ${2:-} == "--resume" ]]; then
    test -f "$1/experiment.py" && test -f "$1/frozen_profiles.json" || {
        echo "Expected a directory created by prepare.py." >&2
        exit 2
    }
else
    "$python" "$source_dir/prepare.py" "$1"
fi
cd "$1"
exec 9>>.study.lock
"$python" -c 'import fcntl,sys
try:
    fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit("An experiment driver already owns this directory.")'
if [[ ${2:-} == "--resume" ]]; then
    export M14_RECOVER_INTERRUPTED=1
fi
export PYTHONPATH="$PWD/src" PROFILE_SETS_DIR="$PWD/configs/profiles"
"$python" -u scripts/run_scenario_characterisation.py --workers 8 --study busy_e0 --out runs/e0.json > e0.log 2>&1
"$python" -u scripts/generate_round0_dataset.py --n 288 --workers 8 --study busy_round0 > round0.log 2>&1
"$python" verify_inputs.py
fixed_meter="$("$python" -c 'import json; key=json.load(open("inputs_verified.json"))["best_single_constant_by_e0_counted_tts"]; print(f"u={int(key[1:]) / 100:.1f}")')"
for split in test ood; do
    "$python" -u scripts/eval_policy_profiles_sumo.py --policies "$fixed_meter" u=1.0 \
        --set "$split" --study busy_constants --workers 4 --network-dir "data/networks/constant_$split" \
        --out "runs/constants/$split.jsonl" >> constants.log 2>&1
done
"$python" -u experiment.py >> experiment.log 2>&1
"$python" audit.py
"$python" plot_transfer.py results_verified.json transfer.png
