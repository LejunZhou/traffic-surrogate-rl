"""Compare the validation-selected M13 mix2 policy with ALINEA and PI-ALINEA.

Run after the plain ALINEA evaluations in runs/eval/m13_alinea_comparison.
Uses full-episode TTS; resamples paired demand profiles, retaining all seeds
within a profile. Positive percentage reduction means the PPO policy is better.
"""

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def read_rows(relative_path, split):
    path = ROOT / relative_path
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    keys = [(r["profile_set"], r["profile_index"], r["sumo_seed"]) for r in rows]
    profiles = json.loads((ROOT / f"configs/profiles/{split}.json").read_text())
    expected = {(split, p["index"], seed)
                for p in profiles["profiles"] for seed in p["sumo_seeds"]}
    assert len(rows) == len(set(keys)) == len(expected), path
    assert set(keys) == expected, path
    assert all(np.isfinite(r["tts_veh_h"]) and r["tts_veh_h"] > 0 for r in rows), path
    return dict(zip(keys, rows)), {
        "path": str(relative_path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "profile_file_sha256": hashlib.sha256(
            (ROOT / f"configs/profiles/{split}.json").read_bytes()).hexdigest(),
    }


def main():
    manifest = json.loads((ROOT / "runs/study/m13/arms.json").read_text())
    arms = {arm["name"]: arm for arm in manifest["arms"]}
    policy = next(p for p in arms["A1 aggregation (N0=240, mix2)"]["points"] if p["round"] == 4)
    pi_alinea = arms["ALINEA"]["points"][0]
    tuning = json.loads((ROOT / "_progress/m11_alinea_tuning.json").read_text())
    plain = min((p for p in tuning["stage2"] if p.startswith("alinea:")),
                key=lambda p: (tuning["stage2"][p]["n_catastrophic"] > 0,
                               -tuning["stage2"][p]["mean"]))
    assert plain == "alinea:ki=20,rho=26,det=13"
    assert pi_alinea["policy"] == tuning["best_alinea"]
    report = {
        "policy": policy["policy"], "round": 4,
        "selection": "Round selected by SUMO validation return, not test results",
        "plain_alinea": plain, "pi_alinea": pi_alinea["policy"],
        "bootstrap": {"unit": "paired demand profile, averaging its 3 SUMO seeds",
                      "replicates": 40000, "seed": 0, "interval": "95% percentile"},
        "reduction_formula": "100 * (baseline_mean_TTS - PPO_mean_TTS) / baseline_mean_TTS",
        "scope": "M13 scenario v2; one policy training run; no across-training-seed inference",
        "evaluation_inputs": {
            str(p): hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
            for p in ("configs/sumo/scenario_v2.yaml",
                      "runs/aggregation/m13_mix2_s0/ppo_r4/config.yaml",
                      "runs/surrogate/plant_v2_r0s240_mix2/manifest.json",
                      "scripts/eval_policy_profiles_sumo.py",
                      "src/sumo_env/rollout.py")
        },
        "splits": {},
    }
    md = ["# M13: matched ALINEA comparison", "",
          "Policy: mix2, validation-selected round 4. Positive reduction means lower PPO TTS.", "",
          "Plain ALINEA was newly simulated; PPO and PI-ALINEA use saved matched SUMO evaluations.", "",
          "| Split | Baseline | Episodes per controller | PPO TTS | Baseline TTS | TTS reduction | 95% CI |",
          "|---|---|---:|---:|---:|---:|---|" ]
    for split in ("test", "ood"):
        current, source = read_rows(policy[split], split)
        keys = sorted(current)
        result = {"policy_source": source, "comparisons": {}}
        for label, spec, path in [
            ("ALINEA", plain, f"runs/eval/m13_alinea_comparison/alinea_{split}.jsonl"),
            ("PI-ALINEA", pi_alinea["policy"], pi_alinea[split]),
        ]:
            baseline, baseline_source = read_rows(path, split)
            assert set(baseline) == set(current)
            assert {r["policy"] for r in baseline.values()} == {spec}
            assert {r["policy"] for r in current.values()} == {policy["policy"]}
            for key in keys:
                assert np.isclose(current[key]["offered_veh"], baseline[key]["offered_veh"], atol=1e-5, rtol=0)
            profile_ids = sorted({key[1] for key in keys})
            x = np.array([np.mean([current[k]["tts_veh_h"] for k in keys if k[1] == p]) for p in profile_ids])
            b = np.array([np.mean([baseline[k]["tts_veh_h"] for k in keys if k[1] == p]) for p in profile_ids])
            rng = np.random.default_rng(0)
            indices = rng.integers(0, len(x), (40000, len(x)))
            xb, bb = x[indices].mean(axis=1), b[indices].mean(axis=1)
            reduction = 100 * (b.mean() - x.mean()) / b.mean()
            ci = np.quantile(100 * (bb - xb) / bb, [.025, .975]).tolist()
            metrics = {}
            for metric in ("tts_veh_h", "return", "final_queue", "max_queue", "served_veh", "breakdown"):
                metrics[metric] = {
                    "ppo": float(np.mean([current[k][metric] for k in keys])),
                    "baseline": float(np.mean([baseline[k][metric] for k in keys])),
                }
            result["comparisons"][label] = {
                "baseline_source": baseline_source, "n_pairs": len(keys), "n_profiles": len(x),
                "mean_metrics": metrics, "tts_reduction_percent": float(reduction),
                "tts_reduction_percent_ci95": ci,
                "ppo_minus_baseline_tts_ci95": np.quantile(xb - bb, [.025, .975]).tolist(),
            }
            md.append(f"| {split} | {label} | {len(keys)} | {x.mean():.3f} | {b.mean():.3f} | {reduction:+.2f}% | [{ci[0]:+.2f}%, {ci[1]:+.2f}%] |")
        report["splits"][split] = result
    md += ["", "TTS is in vehicle-hours. Intervals resample demand profiles with all three seeds kept together; they do not quantify variation across independent policy-training runs.",
           "", "ALINEA and PI-ALINEA parameters were selected using validation results. The PI variant remains the original main baseline; reporting plain ALINEA does not replace it.",
           "", "The abstract's 18.2% and 20.5% figures compare against the initial surrogate-trained policy and must not be reused for either ALINEA comparison."]
    out = ROOT / "_progress/m13_alinea_comparison"
    out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
