"""Evaluate the ACC MPC controller with the frozen three-lane SUMO environment."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

from audit import read, sha, verified_request

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / "m14/runs/m15_busy_baselines"
OUT = REPO / "m14/runs/m15_mpc"
PLANNER = REPO / "m14/src/rl/surrogate_mpc.py"
sys.path.insert(0, str(ROOT/"src"))


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def prepare():
    env = None
    jobs = []
    resources = [PLANNER, Path(__file__), ROOT/"configs/scenario.yaml", ROOT/"configs/demand.yaml"]
    for relative in ["rl/sumo_env_wrapper.py","rl/reward.py","sumo_env/rollout.py",
                     "sumo_env/parallel_rollouts.py","sumo_env/native_transport.py","surrogate/deeponet.py"]:
        resources.append(ROOT/"src"/relative)
    for seed in range(3):
        directory = ROOT / f"runs/aggregation/deeponet_s{seed}"
        last = read(directory/"rounds.json")[-1]
        ensemble = Path(last["ensemble_after"])
        members = read(ensemble/"manifest.json")["members"]
        assert len(members)==5 and ensemble.name=="ensemble_r5"
        resources += [directory/"rounds.json", ensemble/"manifest.json", *(ensemble/m for m in members)]
        for split in ("test","ood"):
            pf = ROOT/f"configs/profiles/{split}.json"
            resources.append(pf)
            assert sha(pf) == read(ROOT/"frozen_profiles.json")[pf.name]
            profiles = {(p["set"],p["index"]): p for p in read(pf)["profiles"]}
            ref = ROOT/f"runs/study/deeponet/eval/A1_s{seed}_{split}.jsonl"
            resources += [ref, ref.with_suffix(".request.json")]
            request = verified_request(ref, profiles)
            config = {k:v for k,v in request["environment"].items() if k!="network_dir"}
            assert env is None or env==config
            env = config
            for p in profiles.values():
                for ss in p["sumo_seeds"]:
                    jobs.append(dict(name=f"s{seed}_{split}_{p['index']:03d}_{ss}",
                                     seed=seed, split=split, profile=p, sumo_seed=ss,
                                     policy=f"mpc:{ensemble},H=20,iters=30,terminal=0.5",
                                     out_dir=str(OUT/"traces"), purpose=f"eval_{split}"))
    assert env["count_system_tts"] and env["reward"]["num_lanes"]==3 and env["ramp_discharge_vph"]==1800
    assert len(jobs)==len({j['name'] for j in jobs})==378
    manifest = dict(env=dict(env,sumo_backend="libsumo"),jobs=jobs,
                    hashes={str(p.relative_to(REPO)):sha(p) for p in resources})
    manifest["fingerprint"]=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    path=OUT/"manifest.json"
    if path.is_file() and read(path)!=manifest:
        raise RuntimeError("The saved evaluation manifest differs from the requested inputs.")
    save(path,manifest)
    return manifest


def initialize(env):
    from sumo_env import parallel_rollouts
    # Use the lane-aware planner with the exact environment and plant snapshot used for M15.
    spec=importlib.util.spec_from_file_location("rl.surrogate_mpc", PLANNER)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    parallel_rollouts._worker_init(env, str(OUT/"network"))


def episode(job):
    from sumo_env import parallel_rollouts as runner
    result=runner._run_job(job)
    if not result["ok"]:
        raise RuntimeError(result["error"])
    m=result["metrics"]
    ctrl=runner._POLICY_CACHE[job["policy"]]
    path=Path(result["path"])
    assert len(ctrl.wall)==120 and ctrl.w.num_lanes==3 and len(ctrl.members)==5
    with np.load(path) as trace:
        assert trace["density"].shape==(19,120) and trace["num_mainline_lanes"]==3
        assert np.isfinite(trace["action"]).all() and np.all((trace["action"]>=0)&(trace["action"]<=1))
    assert np.isfinite([m["tts_veh_h"],m["episode_queue_mean"],m["episode_queue_max"]]).all()
    row=dict(name=job["name"],seed=job["seed"],split=job["split"],profile_index=job["profile"]["index"],
             sumo_seed=job["sumo_seed"],metrics=m,solve_times_s=ctrl.wall,trace_sha256=sha(path))
    save(OUT/"episodes"/(job["name"]+".json"),row)
    return job["name"]


def main(workers):
    os.environ["PATH"]=str(Path(sys.executable).parent)+os.pathsep+os.environ["PATH"]
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS"):
        os.environ[key]="1"
    for folder in ("episodes","traces"):
        (OUT/folder).mkdir(parents=True,exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=prepare()
        missing=[]
        for j in manifest["jobs"]:
            rec=OUT/"episodes"/(j["name"]+".json")
            if not rec.exists():
                missing.append(j)
            else:
                assert read(rec)["trace_sha256"]==sha(OUT/"traces"/(j["name"]+".npz"))
        start=time.monotonic()
        print(f"Starting {len(missing)} missing episodes with {workers} workers",flush=True)
        with mp.get_context("spawn").Pool(workers,initializer=initialize,initargs=(manifest["env"],)) as pool:
            for i,name in enumerate(pool.imap_unordered(episode,missing),1):
                if i==1 or i%8==0 or i==len(missing):
                    print(f"{378-len(missing)+i}/378 {name} {time.monotonic()-start:.0f}s elapsed",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=8)
    main(parser.parse_args().workers)
