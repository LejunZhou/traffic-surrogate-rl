"""Run an alternative surrogate through the ACC aggregation and evaluation pipeline."""
import os
import sys

import run_gru_direct_baseline as study


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ('mlp', 'fno', 'ctm_residual', 'ctm_calibrated', 'deeponet', 'gru_direct'):
        raise SystemExit('usage: run_dynamics_baseline.py {mlp,fno,ctm_residual,ctm_calibrated,deeponet,gru_direct} --stage {train,ppo,evaluate,report,all}')
    family = sys.argv.pop(1)
    if 'smoke' in sys.argv:
        raise SystemExit('use --stage all and explicit small budgets for an integration run')
    study.PREFIX = family
    study.CONFIG = f'configs/{family}.yaml'
    study.ENSEMBLE = f'runs/{family}/round0'
    study.OUT = f'runs/study/{family}'
    study.LABEL = {'mlp': 'MLP-PPO', 'fno': 'FNO-PPO', 'ctm_residual': 'Hybrid CTM-PPO',
                   'ctm_calibrated': 'Calibrated CTM-PPO', 'deeponet': 'DeepONet-PPO', 'gru_direct': 'GRU-direct-PPO'}[family]
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    study.main()


if __name__ == '__main__':
    main()
