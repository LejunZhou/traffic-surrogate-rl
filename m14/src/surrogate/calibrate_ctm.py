"""Bounded CTM calibration on recorded boundary histories, never test trajectories.

Parameter proposals and ranking use the training split. A fixed shortlist is
selected on validation trajectories. The reported errors are input-history
replay errors, not closed-loop policy-transfer errors. Density labels are used
only for scoring; every CTM replay starts from its prescribed empty state.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from surrogate.ctm import CTMParams, CTMPlant
from surrogate.deeponet import PlantNormalisation
from utils.config import load_config


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _config(value: dict | str | Path) -> tuple[dict, dict]:
    if isinstance(value, dict):
        cfg = copy.deepcopy(value)
        raw = json.dumps(cfg, sort_keys=True, allow_nan=False).encode()
        return cfg, {"path": None, "sha256": hashlib.sha256(raw).hexdigest(), "hash_kind": "canonical_json"}
    path = Path(value).resolve()
    return load_config(str(path)), {"path": str(path), "sha256": _hash(path), "hash_kind": "file"}


def _resolve(store: Path, name: str) -> Path:
    path = Path(name)
    return (path if path.is_absolute() else store / path).resolve()


def validate_splits(store: Path) -> tuple[dict, dict[str, int]]:
    """Reject empty fit/selection sets and path aliases across all three splits.

    Test filenames are checked for overlap, but their files are never opened.
    """
    split = json.loads((store / "split_index.json").read_text())
    seen: dict[Path, str] = {}
    for label in ("train", "val", "test"):
        names = split.get(label, [])
        if not isinstance(names, list):
            raise ValueError(f"{label} split must be a list")
        if label != "test" and not names:
            raise ValueError(f"CTM calibration requires a nonempty {label} split; no fallback is allowed")
        for name in names:
            path = _resolve(store, name)
            if path in seen:
                raise ValueError(f"duplicate/overlapping trajectory in {seen[path]} and {label}: {path}")
            seen[path] = label
    index_path = store / "index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"round provenance requires {index_path}")
    entries = json.loads(index_path.read_text())["entries"]
    rounds = {_resolve(store, row["file"]): int(row["round"]) for row in entries}
    for name in split["train"] + split["val"]:
        if _resolve(store, name) not in rounds:
            raise ValueError(f"trajectory missing from store index: {name}")
    return split, {name: rounds[_resolve(store, name)] for name in split["train"] + split["val"]}


def _subset(files: list[str], rounds: dict[str, int], limit: int | None, seed: int) -> list[str]:
    """Round-stratified cap: round-robin allocation gives every round coverage."""
    if limit is None or limit >= len(files):
        return list(files)
    if limit <= 0:
        raise ValueError("file limits must be positive or null")
    groups: dict[int, list[str]] = {}
    for name in files:
        groups.setdefault(rounds[name], []).append(name)
    if limit < len(groups):
        raise ValueError(f"max_train_files={limit} cannot cover {len(groups)} aggregation rounds")
    rng = np.random.default_rng(seed)
    groups = {key: [names[i] for i in rng.permutation(len(names))] for key, names in sorted(groups.items())}
    selected: list[str] = []
    while len(selected) < limit:
        for names in groups.values():
            if names and len(selected) < limit:
                selected.append(names.pop())
    selected_set = set(selected)
    return [name for name in files if name in selected_set]


def _geometry(scenario: dict) -> dict:
    net, sim, det = scenario["network"], scenario["simulation"], scenario["detectors"]
    duration, dt = float(sim["duration_s"]), float(sim["dt_ctrl_s"])
    if dt <= 0 or duration <= 0 or not np.isclose(duration / dt, round(duration / dt)):
        raise ValueError("duration_s must be a positive integer multiple of dt_ctrl_s")
    if int(net.get("num_lanes", 1)) != 1:
        raise ValueError("this CTM calibration supports the single-mainline-lane scenario only")
    x = float(det["start_position_m"]) + np.arange(int(det["n_detectors"])) * float(det["spacing_m"])
    length = float(net["highway_length_m"])
    if len(x) == 0 or np.any(x < 0) or np.any(x > length) or np.any(np.diff(x) <= 0):
        raise ValueError("invalid detector geometry")
    return {"highway_length_m": length, "ramp_position_m": float(net["ramp_position_m"]),
            "dt_ctrl_s": dt, "duration_s": duration, "x_grid_m": x.tolist(),
            "K": int(round(duration / dt))}


def _load_batch(store: Path, files: list[str], geometry: dict) -> dict:
    """Load only explicitly selected trajectories and enforce the observed contract."""
    arrays_by_key = {key: [] for key in ("mainline_demand", "ramp_inflow_vph", "density", "outflow_vph")}
    k, nx = geometry["K"], len(geometry["x_grid_m"])
    expected_t = np.arange(k) * geometry["dt_ctrl_s"]
    hashes = []
    for name in files:
        path = _resolve(store, name)
        with np.load(path, allow_pickle=False) as data:
            missing = set(arrays_by_key) | {"x_grid", "t_grid", "meta"}
            missing -= set(data.files)
            if missing:
                raise ValueError(f"{path}: missing trajectory contract fields {sorted(missing)}")
            meta = json.loads(str(data["meta"]))
            saved_scenario = meta.get("scenario", {})
            if saved_scenario:
                saved_geometry = _geometry(saved_scenario)
                for key in ("highway_length_m", "ramp_position_m", "dt_ctrl_s", "duration_s"):
                    if not np.isclose(saved_geometry[key], geometry[key]):
                        raise ValueError(f"{path}: saved scenario {key} mismatch")
            for key in ("dt_ctrl_s", "highway_length_m"):
                value = meta.get(key, saved_geometry[key] if saved_scenario else None)
                if value is None or not np.isclose(float(value), geometry[key]):
                    raise ValueError(f"{path}: scenario {key} mismatch or missing metadata")
            if "ramp_position_m" in meta and not np.isclose(float(meta["ramp_position_m"]), geometry["ramp_position_m"]):
                raise ValueError(f"{path}: scenario ramp_position_m mismatch")
            for key, expected in (("x_grid", np.asarray(geometry["x_grid_m"])), ("t_grid", expected_t)):
                actual = np.asarray(data[key])
                if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=0, atol=1e-4):
                    raise ValueError(f"{path}: scenario {key} geometry/timing mismatch")
            for key in arrays_by_key:
                array = np.asarray(data[key], dtype=np.float64)
                shape = (nx, k) if key == "density" else (k,)
                if array.shape != shape or not np.all(np.isfinite(array)) or np.any(array < 0):
                    raise ValueError(f"{path}: invalid {key}; expected finite nonnegative {shape}")
                arrays_by_key[key].append(array.T if key == "density" else array)
        hashes.append({"file": name, "resolved_path": str(path), "sha256": _hash(path)})
    return {**{key: np.stack(value) for key, value in arrays_by_key.items()}, "files": list(files), "provenance": hashes}


def _normalization(store: Path, split: dict, config: dict) -> tuple[PlantNormalisation, dict]:
    normal_store = config.get("data", {}).get("normalization_store")
    normal_store = Path(normal_store).resolve() if normal_store else store
    path = normal_store / "split_index.json"
    source = split if normal_store == store else json.loads(path.read_text())
    md = source["metadata"]
    rounds = md.get("rounds")
    if rounds is None:
        index = json.loads((normal_store / "index.json").read_text())["entries"]
        rounds = sorted({int(row["round"]) for row in index})
    if list(rounds) != [0]:
        raise ValueError("normalization must come from shared round-0 metadata; set data.normalization_store")
    if not np.isfinite(md["mean_density"]) or not np.isfinite(md["std_density"]) or md["std_density"] <= 0:
        raise ValueError("round-0 normalization requires finite mean and positive density std")
    scales = config.get("data", {}).get("normalisers", {})
    values = [float(scales.get(key, default)) for key, default in
              (("mainline_demand", 2500), ("ramp_inflow", 1600), ("flow", 2500))]
    if not all(np.isfinite(x) and x > 0 for x in values):
        raise ValueError("normalization scales must be positive and finite")
    norm = PlantNormalisation(float(md["mean_density"]), float(md["std_density"]), *values)
    return norm, {"store": str(normal_store), "split_index_sha256": _hash(path),
                  "source": "shared round-0 training metadata", "values": norm.to_dict()}


def replay_metrics(plant: CTMPlant, batch: dict, dt_ctrl_s: float, batch_size: int = 32) -> dict:
    """Score causal replay; retain equal weight per trajectory, including zero targets."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    rows = []
    for start in range(0, len(batch["files"]), batch_size):
        stop = start + batch_size
        rho, out = plant.rollout(batch["mainline_demand"][start:stop], batch["ramp_inflow_vph"][start:stop])
        rho_true, out_true = batch["density"][start:stop], batch["outflow_vph"][start:stop]
        rho, out = np.asarray(rho), np.asarray(out)
        if rho.shape != rho_true.shape or out.shape != out_true.shape:
            raise ValueError("CTM rollout output shapes do not match the recorded trajectory grid")
        if not np.all(np.isfinite(rho)) or not np.all(np.isfinite(out)):
            raise ValueError("CTM rollout produced nonfinite predictions")
        for i, name in enumerate(batch["files"][start:stop]):
            r, q, rt, qt = rho[i], out[i], rho_true[i], out_true[i]
            cumulative_error = np.cumsum(q - qt) * dt_ctrl_s / 3600.0
            cumulative_true = np.cumsum(qt) * dt_ctrl_s / 3600.0
            rows.append({"file": name,
                         "rel_l2_density": float(np.linalg.norm(r - rt) / max(np.linalg.norm(rt), 1e-6)),
                         "mae_density_veh_km": float(np.mean(np.abs(r - rt))),
                         "rel_l2_flow": float(np.linalg.norm(q - qt) / max(np.linalg.norm(qt), 1e-6)),
                         "mae_flow_vph": float(np.mean(np.abs(q - qt))),
                         "cumulative_exit_mae_veh": float(np.mean(np.abs(cumulative_error))),
                         "cumulative_exit_rel_l2": float(np.linalg.norm(cumulative_error) / max(np.linalg.norm(cumulative_true), 1e-6)),
                         "final_exit_abs_error_veh": float(abs(cumulative_error[-1])),
                         "final_exit_relative_error": float(abs(cumulative_error[-1]) / max(abs(cumulative_true[-1]), 1e-6))})
    metrics = {key: float(np.mean([row[key] for row in rows])) for key in rows[0] if key != "file"}
    metrics["selection_score"] = metrics["rel_l2_density"] + metrics["rel_l2_flow"]
    return {"n_trajectories": len(rows), "interpretation": "causal replay on recorded input histories; not closed-loop transfer",
            "metrics": metrics, "rows": rows}


def _proposals(scenario: dict, config: dict, seed: int, count: int) -> tuple[list[str], list[tuple[str, dict]]]:
    if count < 1:
        raise ValueError("n_candidates must be positive")
    model = config.get("model", {})
    variants = [model["variant"]] if "variant" in model else list(model.get("variants", ["plain"]))
    if not variants or len(variants) != len(set(variants)) or set(variants) - {"plain", "capacity_drop"}:
        raise ValueError("model.variant/variants must contain plain and/or capacity_drop without duplicates")
    if count < len(variants):
        raise ValueError("n_candidates must provide at least one candidate per requested variant")
    initial = {**asdict(CTMParams()),
               "free_flow_speed_kmph": float(scenario["network"]["speed_limit_mps"]) * 3.6,
               "jam_density_veh_km": float(scenario["detectors"]["jam_density_veh_km"]),
               **model.get("initial_params", {}), **config.get("initial_params", {})}
    bounds = dict(config.get("search", {}).get("bounds", {}))
    for key, bound in bounds.items():
        if key not in asdict(CTMParams()):
            raise ValueError(f"unknown CTM search parameter: {key}")
        if len(bound) != 2 or not all(np.isfinite(float(x)) for x in bound) or bound[0] > bound[1]:
            raise ValueError(f"invalid parameter bounds for {key}")
    rng = np.random.default_rng(seed)
    candidates = []
    for i in range(count):
        variant = variants[i % len(variants)]
        candidate = dict(initial)
        if i >= len(variants):
            candidate.update({key: float(rng.uniform(*bound)) for key, bound in bounds.items()})
        if variant == "plain":
            candidate["capacity_drop_fraction"] = 0.0
            candidate["capacity_drop_on_density"] = initial["capacity_drop_on_density"]
            candidate["capacity_drop_off_density"] = initial["capacity_drop_off_density"]
        elif candidate["capacity_drop_fraction"] == 0 and (i < len(variants) or "capacity_drop_fraction" not in bounds):
            candidate["capacity_drop_fraction"] = 0.15
        if variant == "capacity_drop" and candidate["capacity_drop_fraction"] <= 0:
            raise ValueError("capacity_drop variant requires a positive capacity_drop_fraction")
        candidates.append((variant, candidate))
    return variants, candidates


def calibrate(store: str | Path, scenario: dict | str | Path, config: dict | str | Path,
              out: str | Path, seed: int = 0, *, max_train_files: int | None = None,
              max_val_files: int | None = None, n_candidates: int | None = None) -> dict:
    """Fit a bounded physical baseline and save a CTMPlant-compatible manifest.

    Limits override the config when supplied. Set config search.max_train_files
    or search.max_val_files to null for all trajectories. Test is never loaded.
    """
    started = time.perf_counter()
    store, out = Path(store).resolve(), Path(out).resolve()
    if (out / "manifest.json").exists() or (out / "calibration.json").exists():
        raise FileExistsError(f"calibration output already exists: {out}; use a new run directory")
    cfg, cfg_source = _config(config)
    scenario_cfg, scenario_source = _config(scenario)
    geometry = _geometry(scenario_cfg)
    split, rounds = validate_splits(store)
    norm, norm_source = _normalization(store, split, cfg)
    search = cfg.get("search", {})
    train_limit = max_train_files if max_train_files is not None else search.get("max_train_files", 64)
    val_limit = max_val_files if max_val_files is not None else search.get("max_val_files")
    train_files = _subset(split["train"], rounds, train_limit, seed)
    val_files = _subset(split["val"], rounds, val_limit, seed + 1)
    train = _load_batch(store, train_files, geometry)
    val = _load_batch(store, val_files, geometry)
    count = int(n_candidates if n_candidates is not None else search.get("n_candidates", 32))
    batch_size = int(search.get("batch_size", 32))
    shortlist_size = int(search.get("validation_shortlist", 4))
    if shortlist_size < 1:
        raise ValueError("validation_shortlist must be positive")
    requested_variants = cfg.get("model", {}).get("variants", ["plain"])
    n_variants = 1 if "variant" in cfg.get("model", {}) else len(requested_variants)
    refinement_count = min(int(search.get("local_refinement_candidates", 0)), max(0, count - n_variants))
    if refinement_count < 0:
        raise ValueError("local_refinement_candidates must be nonnegative")
    variants, proposals = _proposals(scenario_cfg, cfg, seed, count - refinement_count)
    log = []
    def score_candidate(i, variant, params, proposal_source):
        tick = time.perf_counter()
        row = {"candidate": i, "variant": variant, "params": params, "proposal_source": proposal_source}
        try:
            plant = CTMPlant.from_scenario(scenario_cfg, params=params, norm=norm)
            report = replay_metrics(plant, train, geometry["dt_ctrl_s"], batch_size)
            row.update(status="ok", train=report["metrics"])
        except ValueError as error:
            row.update(status="invalid", error=str(error))
        row["train_wall_s"] = time.perf_counter() - tick
        log.append(row)
    for i, (variant, params) in enumerate(proposals):
        score_candidate(i, variant, params, "initial" if i < len(variants) else "global_uniform")
    rng_refine = np.random.default_rng(seed + 104729)
    radius = float(search.get("local_refinement_radius", 0.15))
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("local_refinement_radius must be positive")
    for i in range(refinement_count):
        variant = variants[i % len(variants)]
        eligible = [row for row in log if row["status"] == "ok" and row["variant"] == variant]
        if not eligible:
            continue
        best_train = min(eligible, key=lambda row: (row["train"]["selection_score"], row["candidate"]))
        params = dict(best_train["params"])
        for key, (lo, hi) in search.get("bounds", {}).items():
            if variant == "plain" and key.startswith("capacity_drop_"):
                continue
            params[key] = float(np.clip(params[key] + rng_refine.normal(0, radius * (hi - lo)), lo, hi))
        score_candidate(len(proposals) + i, variant, params, "train_only_local_refinement")
    valid = [row for row in log if row["status"] == "ok"]
    if not valid:
        raise ValueError(f"all CTM candidates failed: {[row.get('error') for row in log]}")
    # Equal validation opportunities per variant; validation never steers proposals.
    shortlist = []
    for variant in variants:
        eligible = [row for row in valid if row["variant"] == variant]
        shortlist.extend(sorted(eligible, key=lambda row: (row["train"]["selection_score"], row["candidate"]))[:shortlist_size])
    for row in shortlist:
        tick = time.perf_counter()
        plant = CTMPlant.from_scenario(scenario_cfg, params=row["params"], norm=norm)
        row["val"] = replay_metrics(plant, val, geometry["dt_ctrl_s"], batch_size)["metrics"]
        row["val_wall_s"] = time.perf_counter() - tick
    selected = min(shortlist, key=lambda row: (row["val"]["selection_score"], row["candidate"]))
    variant = selected["variant"]
    plant = CTMPlant.from_scenario(scenario_cfg, params=selected["params"], norm=norm)
    full_train = bool(search.get("report_full_train", True))
    report_train = _load_batch(store, split["train"], geometry) if full_train and train_files != split["train"] else train
    train_report = replay_metrics(plant, report_train, geometry["dt_ctrl_s"], batch_size)
    val_report = replay_metrics(plant, val, geometry["dt_ctrl_s"], batch_size)
    out.mkdir(parents=True, exist_ok=True)
    plant.save(out / "manifest.json")
    manifest = json.loads((out / "manifest.json").read_text())
    report = {"format_version": 1, "model_family": "ctm", "variant": variant, "seed": int(seed),
              "store": str(store), "scenario": scenario_source, "config": cfg_source, "effective_config": cfg,
              "effective_limits": {"max_train_files": train_limit, "max_val_files": val_limit, "n_candidates": count},
              "geometry": geometry, "normalization": norm_source, "requested_variants": variants,
              "source_code_hashes": {name: _hash(Path(__file__).with_name(name)) for name in ("ctm.py", "calibrate_ctm.py")},
              "source_hashes": {name: _hash(store / name) for name in ("split_index.json", "index.json")},
              "split_counts": {key: len(split.get(key, [])) for key in ("train", "val", "test")},
              "fit_files": train["provenance"], "validation_files": val["provenance"],
              "train_report_files": report_train["provenance"],
              "fit_round_counts": {str(r): sum(rounds[f] == r for f in train_files) for r in sorted(set(rounds[f] for f in train_files))},
              "subset_rule": "fixed seeded round-stratified subset, round-robin allocation across all training rounds",
              "selection_rule": "rank candidates per variant on training density+outflow relative L2; validation selects from equal per-variant shortlists; no validation-dependent parameter search",
              "selected_candidate": selected["candidate"], "selected_params": selected["params"],
              "validation_shortlist": [row["candidate"] for row in shortlist],
              "best_by_variant": {v: {"candidate": min((row for row in shortlist if row["variant"] == v), key=lambda row: row["val"]["selection_score"])["candidate"],
                                      "val_selection_score": min(row["val"]["selection_score"] for row in shortlist if row["variant"] == v)}
                                  for v in variants if any(row["variant"] == v for row in shortlist)},
              "train_metrics": train_report["metrics"], "val_metrics": val_report["metrics"],
              "test_evaluated": False, "test_files_opened": 0,
              "interpretation": "causal replay on recorded inputs; no closed-loop performance claim",
              "metadata_limit": "legacy rollout metadata verifies length/detectors/timing; merge location checked when encoded",
              "fit_wall_s": time.perf_counter() - started}
    manifest["calibration"] = {"report": "calibration.json", "variant": variant,
                               "selected_candidate": selected["candidate"], "seed": int(seed)}
    for name, value in (("manifest.json", manifest), ("calibration.json", report),
                        ("train_replay.json", train_report), ("val_replay.json", val_report)):
        (out / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    (out / "candidates.jsonl").write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in log))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", required=True)
    parser.add_argument("--scenario", default="configs/scenario.yaml")
    parser.add_argument("--config", default="configs/ctm.yaml")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-train-files", type=int)
    parser.add_argument("--max-val-files", type=int)
    parser.add_argument("--n-candidates", type=int)
    parser.add_argument("--variant", choices=("plain", "capacity_drop"))
    args = parser.parse_args()
    config = args.config
    if args.variant:
        config = load_config(args.config)
        config.setdefault("model", {})["variant"] = args.variant
    manifest = calibrate(args.store, args.scenario, config, args.out, args.seed,
                         max_train_files=args.max_train_files, max_val_files=args.max_val_files,
                         n_candidates=args.n_candidates)
    print(json.dumps({"manifest": str(Path(args.out).resolve() / "manifest.json"),
                      "calibration": manifest["calibration"]}, indent=2))


if __name__ == "__main__":
    main()
