"""Verify direct SUMO-PPO budgets, selected policies and paired transfer results."""

import argparse
import csv
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml
from audit import paired, read, rows, sha, summary, verified_request
from direct_sumo import BUDGETS, SEEDS, SNAPSHOT_EPISODES, checkpoint, folder


def signature(profile):
    return tuple(profile["mainline_vph_blocks"] + profile["ramp_vph_blocks"])


def training_checks(root, seed, excluded):
    from sumo_env.demand_profiles import ProfileFamily

    run = folder(root, seed) / "train"
    config = yaml.safe_load((run / "config.yaml").read_bytes())
    cfg = config["env"]
    assert cfg["type"] == "sumo" and cfg["count_system_tts"] and cfg["reward"]["num_lanes"] == 3
    assert (
        cfg["profiles"]["family"] == "configs/demand.yaml"
        and cfg["density_stats_from"] == "data/round0/metadata.json"
    )
    assert config["training"]["seed"] == seed and config["training"]["total_timesteps"] == 120000
    assert config["training"]["eval_freq"] == 0 and config["training"]["checkpoint_freq"] == 9600
    assert (run / "final_model.zip").is_file() and all(
        checkpoint(root, seed, e).is_file() for e in SNAPSHOT_EPISODES
    )
    ledger = rows(root / f"runs/ledger/m15_direct_s{seed}.jsonl")
    assert len(ledger) == 1000 and all(x["purpose"] == "direct_ppo" for x in ledger)
    result = {
        "train_episodes": len(ledger),
        "ledger_profile_set_labels": sorted({x["profile_set"] for x in ledger}),
    }
    if not (run / "resume_log.jsonl").exists():
        with (run / "monitor.csv").open() as monitor:
            next(monitor)
            episodes = list(csv.DictReader(monitor))
        assert len(episodes) == len(ledger) and all(int(x["l"]) == 120 for x in episodes)
        np.testing.assert_allclose(
            [float(x["r"]) for x in episodes], [x["return"] for x in ledger], rtol=0, atol=0.00001
        )
        road = yaml.safe_load((root / cfg["sumo_config"]).read_bytes())
        base = road["simulation"]["seed"]
        assert [r["sumo_seed"] for r in ledger] == [seed, *range(base + 1, base + len(ledger))]
        family = ProfileFamily.load(root / cfg["profiles"]["family"])
        rng = np.random.default_rng(seed)
        overlap = sum(
            signature(family.sample(rng, "train", i).to_dict()) in excluded for i in range(len(ledger))
        )
        assert overlap == 0
        # DummyVecEnv automatically resets at termination. SUMO therefore leaves
        # the first unused profile's mainline route on disk after the last episode.
        following = family.sample(rng, "train", len(ledger))
        routes = list((root / cfg["network_dir"]).glob("routes_sumo_env*.rou.xml"))
        assert len(routes) == 1
        traffic = [float(x.attrib["vehsPerHour"]) for x in ET.parse(routes[0]).getroot().findall("flow")]
        np.testing.assert_allclose(traffic, following.mainline_blocks, rtol=1e-5)
        result.update(
            replayed_heldout_profile_overlaps=overlap, final_route_verified=True, interrupted=False
        )
    else:
        result["interrupted"] = True
    return result


def verified_scores(root, seed, part, profiles):
    selection = read(folder(root, seed) / "selection.json")
    path = folder(root, seed) / f"{part}.jsonl"
    schedule = {(p["set"], p["index"]): p for p in profiles}
    req = verified_request(path, schedule)
    assert req["environment"]["count_system_tts"]
    keys = sorted((p["set"], p["index"], s) for p in profiles for s in p["sumo_seeds"])
    records = rows(path)
    assert len(records) == len(keys) * len({d["chosen"]["path"] for d in selection.values()})
    out = {}
    for budget, data in selection.items():
        chosen = data["chosen"]
        assert req["dependencies"][chosen["path"]] == sha(Path(chosen["path"])) == chosen["sha256"]
        keyed = {
            (v["profile_set"], v["profile_index"], v["sumo_seed"]): v
            for v in records
            if v["policy"] == chosen["path"]
        }
        assert sorted(keyed) == keys
        arr = np.array([keyed[k]["tts_veh_h"] for k in keys])
        assert np.all(np.isfinite(arr)) and np.all(arr > 0)
        out[budget] = (
            arr,
            sum(v["teleports"] for v in keyed.values()),
            np.mean([v["episode_queue_mean"] for v in keyed.values()]),
        )
    return keys, out, len(records)


def select_by_validation(returns_by_episode, eligible, threshold):
    feasible = [e for e in eligible if returns_by_episode[e].min() >= threshold]
    return max(feasible or eligible, key=lambda e: returns_by_episode[e].mean())


def analyze(root):
    sys.path[:0] = [str(root / "src"), str(root / "scripts")]
    from build_paper_tables import _key

    frozen = read(root / "frozen_profiles.json")
    profiles = {}
    for part in ("val", "test", "ood"):
        p = root / f"configs/profiles/{part}.json"
        assert sha(p) == frozen[p.name]
        profiles[part] = read(p)["profiles"]
    excluded = {signature(p) for schedule in profiles.values() for p in schedule}
    training = {seed: training_checks(root, seed, excluded) for seed in SEEDS}
    selections = {}
    for seed in SEEDS:
        sel = read(folder(root, seed) / "selection.json")
        dev_path = folder(root, seed) / "val.jsonl"
        req = verified_request(dev_path, {(p["set"], p["index"]): p for p in profiles["val"]})
        dev = rows(dev_path)
        assert len(dev) == 18 * len(SNAPSHOT_EPISODES)
        by_ep = {}
        for ep in SNAPSHOT_EPISODES:
            path = checkpoint(root, seed, ep)
            assert sha(path) == req["dependencies"][str(path)]
            matched = [v for v in dev if v["policy"] == str(path)]
            assert sorted(_key(v) for v in matched) == sorted(
                (p["set"], p["index"], p["sumo_seeds"][0]) for p in profiles["val"]
            )
            by_ep[ep] = np.array([v["return"] for v in matched])
        selections[seed] = {}
        for budget, (n, eligible) in BUDGETS.items():
            record = sel[budget]
            assert record["train"] == n and record["validation"] == 18 * len(eligible)
            best = select_by_validation(by_ep, eligible, -250)
            assert best == record["chosen"]["episode"] and list(eligible) == record["candidates"]
            assert np.isclose(by_ep[best].mean(), record["chosen"]["mean"])
            selections[seed][budget] = {
                "checkpoint_episode": best,
                "checkpoint_sha256": sha(checkpoint(root, seed, best)),
                "dev_mean_return": float(by_ep[best].mean()),
                "choice_at_surrogate_minus150_cutoff": select_by_validation(by_ep, eligible, -150),
                "charged_train": n,
                "charged_dev": 18 * len(eligible),
                "total": n + 18 * len(eligible),
            }
    transfer, comparisons, executed = {}, {}, {}
    for part in ("test", "ood"):
        mats = {b: [] for b in BUDGETS}
        tele = {b: [] for b in BUDGETS}
        queues = {b: [] for b in BUDGETS}
        executed[part] = 0
        for seed in SEEDS:
            keys, result, unique = verified_scores(root, seed, part, profiles[part])
            executed[part] += unique
            for budget, (values, ntele, q) in result.items():
                mats[budget].append(values)
                tele[budget].append(ntele)
                queues[budget].append(q)
        mats = {b: np.array(v) for b, v in mats.items()}
        paired_refs = {}
        for fam in ("deeponet", "gru_direct", "mlp", "fno", "ctm_calibrated", "ctm_residual"):
            v = []
            for seed in SEEDS:
                path = root / f"runs/study/{fam}/eval/A1_s{seed}_{part}.jsonl"
                verified_request(path, {(p["set"], p["index"]): p for p in profiles[part]})
                base = sorted(rows(path), key=_key)
                assert [_key(x) for x in base] == keys
                v.append([x["tts_veh_h"] for x in base])
            paired_refs[fam] = np.array(v)
        path = root / f"runs/constants/{part}.jsonl"
        verified_request(path, {(p["set"], p["index"]): p for p in profiles[part]})
        open_rows = sorted([v for v in rows(path) if v["policy"] == "u=1.0"], key=_key)
        assert [_key(x) for x in open_rows] == keys
        opened = np.tile([v["tts_veh_h"] for v in open_rows], (len(SEEDS), 1))
        for budget, matrix in mats.items():
            transfer.setdefault(budget, {})[part] = {
                "tts": summary(matrix.mean(axis=1)),
                "queue": summary(queues[budget]),
                "teleports": tele[budget],
            }
            for fam, ref in paired_refs.items():
                comparisons.setdefault(f"{fam}_vs_direct_{budget}", {})[part] = paired(ref, matrix, keys)
            comparisons.setdefault(f"direct_{budget}_vs_open", {})[part] = paired(matrix, opened, keys)
        comparisons.setdefault("direct_standard_vs_matched", {})[part] = paired(
            mats["standard"], mats["matched"], keys
        )
    report = {
        "training": training,
        "selections": selections,
        "policy_transfer": transfer,
        "paired_reductions": comparisons,
        "newly_executed_heldout_episodes": executed,
        "shared_normalization": read(root / "data/round0/metadata.json"),
        "profile_sha256": frozen,
    }
    parity_file = root / "runs/study/direct_sumo/callback_parity.json"
    if parity_file.is_file():
        callback = read(parity_file)
        reference = next(
            row
            for row in rows(folder(root, 0) / "val.jsonl")
            if row["policy"] == callback["checkpoint"]
            and row["profile_index"] == callback["profile_index"]
            and row["sumo_seed"] == callback["sumo_seed"]
        )
        assert callback["n_steps"] == 120
        assert abs(callback["return"] - reference["return"]) < 1e-4
        assert callback["tts_veh_h"] == reference["tts_veh_h"]
        report["independent_callback_check"] = {
            "episode_return": reference["return"],
            "socket_callback_return": callback["return"],
            "tts_veh_h": reference["tts_veh_h"],
            "profile": callback["profile_index"],
            "traffic_seed": callback["sumo_seed"],
        }
    dest = root / "runs/study/direct_sumo/results_verified.json"
    dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    print(analyze(parser.parse_args().run.resolve()))
