"""Experiment 1: open-loop surrogate landscape (k=0, H=K) over constant u, per member and ensemble mean.
Experiment 2: horizon-objective probes at states of saved rollouts: H=20 vs H=K-k, constants.
Parity check: DiagMPC._cost equals the original SurrogateMPC first-iteration cost at the same z."""
import os, sys, json, inspect, textwrap, copy
from pathlib import Path
from types import SimpleNamespace
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']: os.environ[k]='1'
import numpy as np, torch
torch.set_num_threads(1)
ROOT = Path("/Users/lejunzhou/Desktop/traffic-surrogate-rl"); M14 = ROOT/"m14"
sys.path.insert(0, str(M14/"src")); sys.path.insert(0, str(Path(__file__).parent))
import rl.surrogate_mpc as mod
from rl.surrogate_mpc import SurrogateMPC
from rl.reward import RewardWeights
from surrogate.deeponet import DeepONetEnsemble
from sumo_env.demand_profiles import DemandProfile
from diag_mpc import DiagMPC

STUDY = M14/"runs/study/mpc_three_seed_20260925"
marker = json.loads((STUDY/'eval/mpc_s0_test.request.json').read_text()); cfg = marker['request']['environment']
ENS = cfg['ensemble_dir']
ens = DeepONetEnsemble.load(ENS); w = RewardWeights.from_config(cfg['reward'])
K = ens.K
test = json.loads((M14/"configs/profiles/test.json").read_text())["profiles"]
prof = {p["index"]: DemandProfile.from_dict(p) for p in test}

def fresh(H):
    c = DiagMPC(ens, w, discharge_vph=1200.0, horizon=H, iters=0, solver="cem")
    return c

def sync(c, a, k):
    """Put controller c at step k of saved rollout arrays a (offset disabled)."""
    c.reset(SimpleNamespace(mainline_profile=a['mainline_demand'], ramp_profile=a['ramp_arrival']))
    c.k = k
    c.Q = float(a['ramp_queue'][k-1]) if k > 0 else 0.0
    c.q_r_hist[:k] = a['ramp_inflow_vph'][:k]
    c.cum_offered = float(np.sum(a['mainline_demand'][:k].astype(float) + a['ramp_arrival'][:k]) / 120)
    c.cum_served = float(a['outflow_vph'][:k].astype(float).sum() / 120)
    c.rho_offset[:] = 0.0

US = [0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0]

# ---------------- parity check --------------------------------------------------
src = textwrap.dedent(inspect.getsource(SurrogateMPC._solve)).replace('opt.step()', 'self._first_cost = float(cost.detach()); opt.step()')
ns = dict(mod.__dict__); exec(src, ns)
class Orig(SurrogateMPC):
    _solve = ns['_solve']
with np.load(STUDY/'rollouts/mpc_s0_test/eval_test_p00_test026_s100.npz') as f: a26 = {k: f[k] for k in f.files if k != 'meta'}
for kk in (0, 20, 45):
    o = Orig(ens, w, horizon=20, iters=1, discharge_vph=1200.0)
    sync(o, a26, kk); o.z = torch.zeros(20)
    o._solve(kk)
    c = fresh(20); sync(c, a26, kk); P = c._prepare(kk)
    mine, _ = c._cost(torch.full((1, P["H"]), 0.5), P)
    print(f"parity k={kk}: original first-iteration cost {o._first_cost:.5f} | DiagMPC._cost(u=0.5) {float(mine[0]):.5f}")

# ---------------- Experiment 1: open-loop landscape at k=0, H=K -----------------
print("\n=== Experiment 1: surrogate-predicted episode TTS (veh h) for constant u, k=0, H=K (ensemble mean | members) ===")
land = {}
for pi in [0, 3, 9, 18, 22, 26]:
    p = prof[pi]
    c = fresh(K); c.reset(SimpleNamespace(mainline_profile=p.mainline_vph[:K], ramp_profile=p.ramp_vph[:K]))
    P = c._prepare(0)
    U = torch.tensor(US).unsqueeze(1).expand(-1, K).contiguous()
    with torch.no_grad():
        cm, _ = c._cost(U, P)
        per = [c._cost(U, P, members=[m])[0] for m in range(len(c.models))]
    land[pi] = {"u": US, "mean": [float(x) for x in cm], "members": [[float(x) for x in pm] for pm in per]}
    best = US[int(torch.argmin(cm))]
    print(f"profile {pi:2d} (peak d+r {float((p.mainline_vph[:K]+p.ramp_vph[:K]).max()):.0f}): best const u={best:.1f}")
    print("   u    : " + " ".join(f"{u:6.1f}" for u in US))
    print("   mean : " + " ".join(f"{float(x):6.1f}" for x in cm))
    for m, pm in enumerate(per):
        print(f"   m{m}   : " + " ".join(f"{float(x):6.1f}" for x in pm))
json.dump(land, open(Path(__file__).parent/"landscape_surrogate.json", "w"), indent=1)

# ---------------- Experiment 2: horizon probes along saved rollouts ----------------
print("\n=== Experiment 2: horizon objective at saved-rollout states: argmin over constant u (H=20 vs H=K-k) ===")
def probe(name, a, ks):
    print(f"-- {name}")
    print("   k | state: Q  rho_max  pend  u_applied | H=20: best u, cost(u=.2/.5/1) | H=K-k: best u, cost(u=.2/.5/1)")
    for kk in ks:
        row = f"  {kk:3d} | {a['ramp_queue'][kk-1] if kk>0 else 0:5.0f} {a['density'][:,kk-1].max() if kk>0 else 0:6.1f} {a['pending_mainline'][kk-1] if kk>0 else 0:5.0f} {a['action_requested'][kk]:5.2f} |"
        for H in (20, K - kk):
            c = fresh(H); sync(c, a, kk); P = c._prepare(kk)
            U = torch.tensor(US).unsqueeze(1).expand(-1, P["H"]).contiguous()
            with torch.no_grad(): cm, _ = c._cost(U, P)
            b = US[int(torch.argmin(cm))]
            row += f" {b:4.1f} {float(cm[2]):7.2f}/{float(cm[5]):7.2f}/{float(cm[10]):7.2f} |"
        print(row)
probe("MPC rollout, test profile 26 seed 100 (TTS 389)", a26, [0, 5, 10, 15, 20, 30, 45, 60, 80])
with np.load(STUDY/'rollouts/mpc_s0_test/eval_test_p00_test003_s100.npz') as f: a3 = {k: f[k] for k in f.files if k != 'meta'}
probe("MPC rollout, test profile 3 seed 100 (TTS 256)", a3, [0, 5, 10, 15, 20, 30, 45, 60, 80])
with np.load(STUDY/'rollouts/mpc_s0_test/eval_test_p00_test009_s100.npz') as f: a9 = {k: f[k] for k in f.files if k != 'meta'}
probe("MPC rollout, test profile 9 seed 100 (TTS 329)", a9, [0, 5, 10, 15, 20, 30, 45, 60, 80])
# along the PI-ALINEA rollout of profile 26 if saved by the earlier diagnostics
cands = sorted((STUDY/'diagnostics/comparison_rollouts').glob('*026*'))
print("comparison rollouts for profile 26:", [c.name for c in cands])
for cpath in cands:
    with np.load(cpath, allow_pickle=True) as f:
        meta = json.loads(str(f['meta'])) if 'meta' in f.files else {}
        a = {k: f[k] for k in f.files if k != 'meta'}
    probe(f"{cpath.name} policy={meta.get('policy')}", a, [5, 10, 20, 30, 45, 60])
