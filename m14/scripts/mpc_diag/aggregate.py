"""Collect the closed-loop variant results into one table + JSON (with the original MPC, constants and PI-ALINEA)."""
import json, glob, sys
from pathlib import Path
import numpy as np
S = Path(__file__).parent; ROOT = Path("/Users/lejunzhou/Desktop/traffic-surrogate-rl")
profiles = [26, 3, 9, 0, 18]
rows = {}
# references
orig = [json.loads(l) for l in open(ROOT/"m14/runs/study/mpc_three_seed_20260925/eval/mpc_s0_test.jsonl") if l.strip()]
rows["original MPC (paper, Adam H=20 unbounded)"] = {r["profile_index"]: r["tts_veh_h"] for r in orig if r["sumo_seed"] == 100 and r["profile_index"] in profiles}
const = [json.loads(l) for l in open(S/"sumo_constants_subset.jsonl") if l.strip()]
best_const = {}
for p in profiles:
    cc = [(r["tts_veh_h"], r["policy"]) for r in const if r["profile_index"] == p and r["policy"].startswith("u=")]
    best_const[p] = min(cc)
rows["best constant u (per profile, oracle)"] = {p: best_const[p][0] for p in profiles}
rows["constant u=0.3"] = {r["profile_index"]: r["tts_veh_h"] for r in const if r["policy"] == "u=0.3"}
rows["constant u=1"] = {r["profile_index"]: r["tts_veh_h"] for r in const if r["policy"] == "u=1.0"}
rows["PI-ALINEA (paper-tuned)"] = {r["profile_index"]: r["tts_veh_h"] for r in const if r["policy"].startswith("pialinea")}
variants = {}
for d in sorted((S/"variants").glob("*/results.json")):
    res = json.load(open(d)); name = d.parent.name
    rows[name] = {r["profile_index"]: r["tts"] for r in res["rows"]}
    variants[name] = dict(label=res.get("label"), args=res["args"], rows=res["rows"])
hdr = f"{'controller':46s} " + " ".join(f"{'p'+str(p):>7s}" for p in profiles) + "   mean(5)  mean(26,3,9)"
print(hdr)
for name, r in rows.items():
    vals = [r.get(p) for p in profiles]
    m5 = np.mean([v for v in vals if v is not None]) if all(v is not None for v in vals) else float("nan")
    m3 = np.mean([r[p] for p in (26, 3, 9) if p in r]) if all(p in r for p in (26, 3, 9)) else float("nan")
    print(f"{name[:46]:46s} " + " ".join(f"{(v if v is not None else float('nan')):7.1f}" for v in vals) + f"   {m5:7.1f}  {m3:7.1f}")
print("best constants:", {p: best_const[p][1] for p in profiles})
out = dict(protocol="Closed-loop SUMO, seed 100, test profiles 26/3/9/0/18, seed-0 final ensemble (Table II MPC ensemble); DiagMPC variants share the original plant, objective, offset and terminal term and differ only in the inner solver / horizon / regularisation.",
           references={k: v for k, v in rows.items() if k not in variants}, variants=variants, best_constants={p: best_const[p] for p in profiles})
json.dump(out, open(ROOT/"_progress/m14_mpc_diagnosis.json", "w"), indent=1, default=float)
print("written _progress/m14_mpc_diagnosis.json")
