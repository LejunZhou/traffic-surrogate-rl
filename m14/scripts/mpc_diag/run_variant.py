"""Closed-loop SUMO evaluation of one DiagMPC variant on a few test profiles (seed 100)."""
import os, sys, json, time, argparse
from pathlib import Path
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']: os.environ[k]='1'
ROOT = Path("/Users/lejunzhou/Desktop/traffic-surrogate-rl"); M14 = ROOT/"m14"
os.environ['PATH'] = str(ROOT/'.venv-traffic-rl/bin') + os.pathsep + os.environ.get('PATH', ''); os.environ.pop('SCENARIO_OVERLAY', None)
sys.path.insert(0, str(M14/'src')); sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, torch
torch.set_num_threads(1)
from rl.sumo_env_wrapper import SumoEnv
from sumo_env.demand_profiles import DemandProfile
from sumo_env.rollout import rollout_episode, save_rollout_npz
from diag_mpc import make_diag_mpc

ap = argparse.ArgumentParser()
ap.add_argument('--name', required=True); ap.add_argument('--solver', default='adam'); ap.add_argument('--H', type=int, default=20)
ap.add_argument('--iters', type=int, default=30); ap.add_argument('--zmax', type=float, default=4.0); ap.add_argument('--lr', type=float, default=0.1)
ap.add_argument('--no-multistart', action='store_true'); ap.add_argument('--starts', type=float, nargs='*', default=[0.3, 0.7])
ap.add_argument('--pop', type=int, default=64); ap.add_argument('--elites', type=int, default=8); ap.add_argument('--cem-iters', type=int, default=6)
ap.add_argument('--n-seg', type=int, default=0); ap.add_argument('--du', type=float, default=0.0); ap.add_argument('--robust', default='mean'); ap.add_argument('--terminal', type=float, default=0.5); ap.add_argument('--no-offset', action='store_true')
ap.add_argument('--profiles', type=int, nargs='+', default=[26, 3, 9, 0, 18]); ap.add_argument('--seed', type=int, default=100)
ap.add_argument('--ensemble', default=None)
ap.add_argument('--out', default=str(Path(__file__).parent/'variants'))
args = ap.parse_args()

STUDY = M14/'runs/study/mpc_three_seed_20260925'
marker = json.loads((STUDY/'eval/mpc_s0_test.request.json').read_text()); cfg = dict(marker['request']['environment'])
out = Path(args.out)/args.name; out.mkdir(parents=True, exist_ok=True)
cfg['network_dir'] = str(out/'network'); cfg['project_root'] = str(M14)
ens_dir = args.ensemble or cfg['ensemble_dir']
test = {p['index']: p for p in json.loads((M14/'configs/profiles/test.json').read_text())['profiles']}
env = SumoEnv(cfg)
c = make_diag_mpc(ens_dir, env, cfg, solver=args.solver, horizon=args.H, iters=args.iters, lr=args.lr, zmax=args.zmax,
                  multistart=not args.no_multistart, starts=args.starts, pop=args.pop, elites=args.elites,
                  cem_iters=args.cem_iters, n_seg=args.n_seg, du_weight=args.du, robust=args.robust, terminal_weight=args.terminal, offset=not args.no_offset)
print("controller:", c.label, c.spec, flush=True)
rows = []
try:
    for pi in args.profiles:
        pd = test[pi]; pr = DemandProfile.from_dict(pd); t = time.time()
        res = rollout_episode(env, c, reset_options={'profile': pr, 'sumo_seed': args.seed})
        meta = {'profile': pd, 'sumo_seed': args.seed, 'policy': f'diag_mpc_{args.name}', 'controller': c.spec}
        f = out/f'test{pi:03d}_s{args.seed}.npz'; save_rollout_npz(f, res, meta, env=env)
        m = res['metrics']
        row = dict(variant=args.name, profile_index=pi, sumo_seed=args.seed, elapsed_s=round(time.time() - t, 1),
                   tts=m['tts_veh_h'], mean_action=m['mean_action'], breakdown=m['breakdown'],
                   queue_mean=m.get('episode_queue_mean'), queue_max=m.get('episode_queue_max'), served=m['served_veh'],
                   final_pending=m['final_pending_mainline'], mean_solve_s=float(np.mean([tr['solve_s'] for tr in c.trace])))
        rows.append(row); print(json.dumps(row), flush=True)
        json.dump(c.trace, open(out/f'trace_test{pi:03d}.json', 'w'))
        json.dump({'args': vars(args), 'label': c.label, 'rows': rows}, open(out/'results.json', 'w'), indent=1)
finally:
    env.close()
print("done", flush=True)
