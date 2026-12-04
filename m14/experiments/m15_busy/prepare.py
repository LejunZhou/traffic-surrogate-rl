"""Create an isolated three-lane study from the M15 road and the ACC surrogate pipeline."""

import argparse
import hashlib
import json
import shutil
import sys
from contextlib import chdir
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
M14 = HERE.parents[1]
sys.path.insert(0, str(M14 / "src"))
from sumo_env.demand_profiles import build_fixed_sets


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("destination", type=Path)
    args = ap.parse_args()
    root = args.destination.resolve()
    root.mkdir(parents=True, exist_ok=False)
    for name in ("src", "scripts", "configs"):
        shutil.copytree(M14 / name, root / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    c = root / "configs"

    def load(path):
        return yaml.safe_load(path.read_bytes())

    def save(p, obj):
        p.write_text(yaml.safe_dump(obj, sort_keys=False))

    original = M14.parent / "configs"
    family = load(original / "profiles/family_v3.yaml")
    family["version"] = 4
    family["ramp"]["surge"].update(r_base=[500, 850], amplitude=[350, 750], r_max=1400)
    family["ramp"]["const"]["r"] = [750, 1250]
    family["ood"]["early_surge"].update(r_base=[500, 800], amplitude_r=650, r_max=1400)
    save(c / "demand.yaml", family)
    sc = load(original / "sumo/scenario_v4.yaml")
    sc["demand"]["ramp_discharge_vph"] = 1800
    save(c / "scenario.yaml", sc)
    ds = load(original / "experiments/round0_v4.yaml")
    ds["env"].update(
        sumo_config="configs/scenario.yaml",
        profiles={"family": "configs/demand.yaml"},
        count_system_tts=True,
        sumo_backend="libsumo",
    )
    ds["env"]["reward"]["num_lanes"] = 3
    ds["env"]["observation"]["ramp_norm"] = 1800.0
    ds["e0"]["insertion_vph"] = 1800.0
    ds["output"].update(store_dir="data/round0", network_dir="data/networks/dataset")
    save(c / "dataset.yaml", ds)
    ppo = load(c / "ppo.yaml")
    ppo["env"].update(count_system_tts=True, sumo_backend="libsumo", ramp_discharge_vph=1800)
    ppo["env"]["reward"].update(q_ref=5950.0, q_cap=5950.0, num_lanes=3)
    ppo["env"]["observation"].update(demand_norm=6000.0, ramp_norm=1800.0)
    save(c / "ppo.yaml", ppo)
    e = load(c / "env_surrogate.yaml")
    e["env"]["outflow_clip_max"] = 9000.0
    save(c / "env_surrogate.yaml", e)
    for m in ("deeponet", "gru_direct", "mlp", "fno", "ctm_residual"):
        cfg = load(c / f"{m}.yaml")
        cfg["data"]["normalisers"].update(
            mainline_demand=6000.0, ramp_inflow=2000.0, flow=6000.0, outflow_clip_max=9000.0
        )
        cfg["data"]["band"]["rho_min"] = 25.0
        if m in ("deeponet", "gru_direct"):
            cfg["training"].update(shared_grid=True, num_threads=1)
        if m == "ctm_residual":
            cfg["model"]["scenario"] = {**sc, "ctm": {"lane_model": "aggregate"}}
            cfg["model"]["params"].update(
                free_flow_speed_kmph=110.0,
                backward_wave_speed_kmph=22.0,
                jam_density_veh_km=133.0,
                capacity_vph=6600.0,
                merge_capacity_vph=6000.0,
                ramp_priority=0.22,
            )
            cfg["output"].pop("initial_calibration_s", None)
        save(c / f"{m}.yaml", cfg)
    cfg = load(c / "ctm_residual.yaml")
    cfg["model"]["family"] = "ctm_calibrated"
    cfg["model"]["fit"].update(
        parameter_names=[
            "free_flow_speed_kmph",
            "backward_wave_speed_kmph",
            "jam_density_veh_km",
            "capacity_vph",
            "merge_capacity_vph",
            "ramp_priority",
        ],
        bounds=[
            [80.0, 120.0],
            [12.0, 30.0],
            [115.0, 142.857],
            [5500.0, 7800.0],
            [4800.0, 7200.0],
            [0.08, 0.4],
        ],
    )
    cfg["output"]["base_dir"] = "runs/ctm_calibrated"
    save(c / "ctm_calibrated.yaml", cfg)
    # The family path is embedded in each JSON. Keep future replicas portable.
    with chdir(root):
        build_fixed_sets("configs/demand.yaml", "configs/profiles")
    (root / "frozen_profiles.json").write_text(
        json.dumps(
            {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted((c / "profiles").glob("*.json"))
            },
            indent=2,
        )
    )
    for name in ("experiment.py", "verify_inputs.py", "audit.py", "plot_transfer.py"):
        shutil.copy2(HERE / name, root / name)
    print(root)


if __name__ == "__main__":
    main()
