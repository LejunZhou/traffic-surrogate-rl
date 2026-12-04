import collections
import hashlib
import json
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
store = root / "data/round0"
split = json.loads((store / "split_index.json").read_text())
entries = json.loads((store / "index.json").read_text())["entries"]
sets = {s: set(split[s]) for s in ("train", "val", "test")}
assert len(entries) == 692 and len(set.union(*sets.values())) == 692 and sum(map(len, sets.values())) == 692
assert {e["file"] for e in entries} == set.union(*sets.values())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
frozen = json.loads((root / "frozen_profiles.json").read_text())
physical = set()
sizes = {}
for part, n, t in [("val", 18, 1), ("test", 30, 3), ("ood", 12, 3)]:
    p = root / f"configs/profiles/{part}.json"
    assert sha(p) == frozen[p.name]
    ps = json.loads(p.read_text())["profiles"]
    assert len(ps) == n and all(len(a["sumo_seeds"]) == t for a in ps)
    ids = {(a["set"], a["index"], i) for a in ps for i in a["sumo_seeds"]}
    assert len(ids) == n * t
    for a in ps:
        signature = tuple(a["mainline_vph_blocks"] + a["ramp_vph_blocks"])
        assert signature not in physical
        physical.add(signature)
    sizes[part] = len(ids)
curves = []
maxout = 0
within = 0
overlap = collections.defaultdict(set)
totalteleports = 0
for e in entries:
    with np.load(store / e["file"]) as a:
        m = json.loads(str(a["meta"]))
        assert a["density"].shape == (19, 120) and np.isfinite(a["density"]).all()
        assert int(a["num_mainline_lanes"]) == 3
        sig = tuple(m["profile"]["mainline_vph_blocks"] + m["profile"]["ramp_vph_blocks"])
        assert sig not in physical
        overlap[e["split"]].add(sig)
        peak = float(a["outflow_vph"].max())
        maxout = max(peak, maxout)
        within += int(peak > 3000)
        metrics = m["metrics"]
        assert "detector_tts_veh_h" in metrics and metrics["tts_veh_h"] > 0
        totalteleports += metrics["teleports"]
        if m.get("e0") in ("capacity", "feedforward", "flush", "flush2"):
            curves.append((m["profile_draw"], m["e0"], m["name"], metrics["tts_veh_h"]))
byname = collections.defaultdict(list)
for i, k, n, v in curves:
    if k == "capacity":
        byname[n.split("_")[-1]].append(v)
best = min(byname, key=lambda c: np.mean(byname[c]))
changes = []
for i in range(12):
    val = next(r[3] for r in curves if r[0] == i and r[1] == "capacity" and r[2].endswith(best))
    candidates = [r[3] for r in curves if r[0] == i and r[1] != "capacity"]
    changes.append(val - min(candidates))
summary = {
    "split": {k: len(v) for k, v in sets.items()},
    "frozen_episodes_per_policy": sizes,
    "max_observed_exit_vph": maxout,
    "episodes_above_old_3000_clip": within,
    "teleports": totalteleports,
    "heldout_label_profiles_shared_with_model_train": len(overlap["test"] & overlap["train"]),
    "unique_model_test_profiles": len(overlap["test"]),
    "initial_rollouts": len(entries),
    "best_single_constant_by_e0_counted_tts": best,
    "e0_oracle_schedule_gain_over_single_constant": changes,
    "e0_profiles_with_gain_at_least_15": sum(x >= 15 for x in changes),
}
(root / "inputs_verified.json").write_text(json.dumps(summary, indent=2))
print(summary)
