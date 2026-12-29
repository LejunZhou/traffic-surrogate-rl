"""Audit all 378 frozen M15 MPC episodes and compare them with paired PPO evaluations."""
import json
from pathlib import Path

import numpy as np

from audit import read, rows, sha, summary, verified_request

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / "m14/runs/m15_busy_baselines"
OUT = REPO / "m14/runs/m15_mpc"
METRICS = {"tts":"tts_veh_h", "mean_queue":"episode_queue_mean", "max_queue":"episode_queue_max",
           "breakdown":"breakdown","trips":"served_veh","mean_action":"mean_action"}


def bootstrap_saving(mpc, ppo):
    # Resample training seeds and demand profiles, keeping the same traffic draws in both arms.
    rng = np.random.default_rng(2301)
    n = 10000
    seeds = rng.integers(0, mpc.shape[0], size=(n,3,1))
    profiles = rng.integers(0,mpc.shape[1],size=(n,1,mpc.shape[1]))
    ppo_boot = ppo[seeds,profiles].mean(axis=(1,2,3))
    mpc_boot = mpc[seeds,profiles].mean(axis=(1,2,3))
    return dict(percent=100*(1-ppo.mean()/mpc.mean()),
                ci95=np.quantile(100*(1-ppo_boot/mpc_boot),[.025,.975]).tolist())


def collect():
    manifest = read(OUT/"manifest.json")
    for rel, digest in manifest["hashes"].items():
        assert sha(REPO/rel)==digest, rel
    jobs = manifest["jobs"]
    records = {p.stem:read(p) for p in (OUT/"episodes").glob("*.json")}
    assert set(records)=={j["name"] for j in jobs} and len(records)==378
    for j in jobs:
        rec = records[j["name"]]
        assert (rec["profile_index"],rec["sumo_seed"],rec["seed"],rec["split"]) == (
            j["profile"]["index"],j["sumo_seed"],j["seed"],j["split"])
        tr = OUT/"traces"/(j["name"]+".npz")
        assert sha(tr)==rec["trace_sha256"]
        with np.load(tr) as z:
            assert int(z["num_mainline_lanes"])==3 and z["density"].shape==(19,120)
            meta=json.loads(z["meta"].item())
            assert meta["policy"]==j["policy"] and meta["profile"]["index"]==j["profile"]["index"]
            for field in [*METRICS.values(),"teleports","wall_s"]:
                assert rec["metrics"][field]==meta["metrics"][field]
            assert abs(rec["metrics"]["tts_veh_h"]*3600-round(rec["metrics"]["tts_veh_h"]*3600))<1e-5
    archive = read(REPO/"_progress/m15_busy_surrogate_baselines_results.json")
    train_hours = archive["accounted_compute_hours"]["deeponet"]["per_seed"]
    costs=[]
    for s, hr in enumerate(train_hours):
        rounds=read(ROOT/f"runs/aggregation/deeponet_s{s}/rounds.json")
        costs.append([rounds[-1]["cumulative_ee"],hr-sum(r["ppo_wall_s"] for r in rounds)/3600])
    result = dict(model_costs=costs, seed_metrics={}, paired_ppo_saving={}, fingerprint=manifest["fingerprint"])
    for split, nprofiles in [("test",30),("ood",12)]:
        profiles=read(ROOT/f"configs/profiles/{split}.json")["profiles"]
        schedule={(p["set"],p["index"]):p for p in profiles}
        order=sorted((p["index"],t) for p in profiles for t in p["sumo_seeds"])
        assert len(order)==nprofiles*3
        summary_by_seed=[]
        paired=[]
        for s in range(3):
            mpc={(r["profile_index"],r["sumo_seed"]):r["metrics"] for r in records.values() if r["seed"]==s and r["split"]==split}
            path=ROOT/f"runs/study/deeponet/eval/A1_s{s}_{split}.jsonl"
            verified_request(path,schedule)
            ppo={(r["profile_index"],r["sumo_seed"]):r for r in rows(path)}
            assert order==sorted(mpc)==sorted(ppo)
            assert all(mpc[k]["offered_veh"]==ppo[k]["offered_veh"] for k in order)
            summary_by_seed.append({k:float(np.mean([mpc[key][m] for key in order])) for k,m in METRICS.items()})
            paired.append([[mpc[k]["tts_veh_h"],ppo[k]["tts_veh_h"]] for k in order])
        a=np.array(paired).reshape(3,nprofiles,3,2)
        gain=bootstrap_saving(a[:,:,:,0],a[:,:,:,1])
        gain.update(ppo_wins=int((a[:,:,:,1]<a[:,:,:,0]).sum()), n=3*len(order))
        result["paired_ppo_saving"][split]=gain
        result["seed_metrics"][split]=summary_by_seed
        result[split]={k:summary([r[k] for r in summary_by_seed]) for k in METRICS}
    t=np.asarray([r["solve_times_s"] for r in records.values()])
    assert t.shape==(378,120) and np.isfinite(t).all() and (t>0).all()
    result["solve_seconds"]={"mean":float(t.mean()),"p95":float(np.quantile(t,.95)),
                             "max":float(t.max()),"over_30s":int((t>30).sum()),"decisions":t.size}
    result["teleports"]=sum(r["metrics"]["teleports"] for r in records.values())
    result["wall_episode_hours"]=sum(r["metrics"]["wall_s"] for r in records.values())/3600
    return result


if __name__=="__main__":
    data=collect()
    (OUT/"summary.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    print(json.dumps(data,indent=2))
