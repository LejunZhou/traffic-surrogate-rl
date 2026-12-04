"""How long must the horizon be for the TTS objective (ensemble-mean surrogate) to prefer metering at early states?"""
import os, sys, json
from pathlib import Path
from types import SimpleNamespace
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']: os.environ[k]='1'
import numpy as np, torch
torch.set_num_threads(1)
ROOT = Path("/Users/lejunzhou/Desktop/traffic-surrogate-rl"); M14 = ROOT/"m14"
sys.path.insert(0, str(M14/"src")); sys.path.insert(0, str(Path(__file__).parent))
from rl.reward import RewardWeights
from surrogate.deeponet import DeepONetEnsemble
from sumo_env.demand_profiles import DemandProfile
from diag_mpc import DiagMPC
STUDY = M14/"runs/study/mpc_three_seed_20260925"
cfg = json.loads((STUDY/'eval/mpc_s0_test.request.json').read_text())['request']['environment']
ens = DeepONetEnsemble.load(cfg['ensemble_dir']); w = RewardWeights.from_config(cfg['reward']); K = ens.K
test = {p["index"]: DemandProfile.from_dict(p) for p in json.loads((M14/"configs/profiles/test.json").read_text())["profiles"]}
US = [round(0.1*i, 1) for i in range(11)]
def sync(c, a, k):
    c.reset(SimpleNamespace(mainline_profile=a['mainline_demand'], ramp_profile=a['ramp_arrival'])); c.k = k
    c.Q = float(a['ramp_queue'][k-1]) if k > 0 else 0.0; c.q_r_hist[:k] = a['ramp_inflow_vph'][:k]
    c.cum_offered = float(np.sum(a['mainline_demand'][:k].astype(float) + a['ramp_arrival'][:k]) / 120)
    c.cum_served = float(a['outflow_vph'][:k].astype(float).sum() / 120); c.rho_offset[:] = 0.0
HS = [10, 20, 30, 40, 60, 80, 120]
out = {}
for pi in [26, 9, 3, 22, 0]:
    # states taken from the PI-ALINEA rollout when available (well-metered, pre-breakdown), else from the profile at k=0
    f = STUDY/f'rollouts/mpc_s0_test/eval_test_p00_test{pi:03d}_s100.npz'
    with np.load(f) as z: a = {k: z[k] for k in z.files if k != 'meta'}
    print(f"\nprofile {pi}: best constant u over the horizon (argmin of the H-step TTS objective), states from the MPC rollout")
    print("   k  | " + " ".join(f"H={h:<4d}" for h in HS) + "   (best u | cost ratio u=1 vs best)")
    out[pi] = {}
    for kk in [0, 5, 10, 20]:
        row = f"  {kk:3d} | "
        out[pi][kk] = {}
        for H in HS:
            Hh = min(H, K - kk)
            c = DiagMPC(ens, w, discharge_vph=1200.0, horizon=Hh, iters=0, solver="cem"); sync(c, a, kk); P = c._prepare(kk)
            U = torch.tensor(US).unsqueeze(1).expand(-1, P["H"]).contiguous()
            with torch.no_grad(): cm, _ = c._cost(U, P)
            b = int(torch.argmin(cm)); out[pi][kk][H] = [float(x) for x in cm]
            row += f"{US[b]:3.1f}|{float(cm[10]/cm[b]):4.2f} "
        print(row)
json.dump(out, open(Path(__file__).parent/"probe_horizon.json", "w"))
