"""Analyze and cross-score the saved one-lane SUMO replays of six frozen PPO policies."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

RUNS = Path(__file__).resolve().parents[1] / 'runs'
WORK = RUNS / 'gru_deeponet_diagnosis'
GRU = RUNS / 'gru_time_acc_20261125'
PAPER = RUNS / 'imports/drive_20260925/runs/aggregation'
sys.path.insert(0, str(GRU / 'src'))
from sumo_env.rollout import breakdown_flags
from surrogate.deeponet import DeepONetEnsemble


def read_json(path):
    return json.loads(path.read_text())


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def seed(row):
    path = Path(row['policy'])
    return int((path.parent.name if path.name == 'A1_final.zip' else path.stem)[-1])


def load_episodes(split, family):
    if family == 'deep':
        reference = records(GRU / f'runs/reference_eval/{split}.jsonl')
    else:
        reference = [row for s in range(3) for row in records(
            GRU / f'runs/study/gru_direct/eval/A1_s{s}_{split}.jsonl')]
    def indexed(rows):
        entries = {(seed(row), row['profile_index'], row['sumo_seed']): row for row in rows}
        assert len(entries) == len(rows)
        return entries
    original = indexed(reference)
    path = WORK / f'{family}_{split}.jsonl'
    sidecar = read_json(path.with_suffix('.request.json'))
    assert sidecar['status'] == 'complete'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sidecar['output_sha256']
    replay = indexed(records(path))
    assert original.keys() == replay.keys()
    for key, row in replay.items():
        for metric in ('tts_veh_h','return','mean_action','breakdown','episode_queue_mean','episode_queue_max','served_veh'):
            assert original[key][metric] == row[metric], (family, split, key, metric)
    return replay


def policy_plant(family, s):
    deep = family == 'deep'
    directory = PAPER / f'm14_s{s}' if deep else GRU / f'runs/aggregation/gru_direct_s{s}'
    rounds = read_json(directory / 'rounds.json')
    selected = max(rounds, key=lambda r: r['best_sumo_val'])
    assert selected['round'] == ([5,3,4] if deep else [4,3,3])[s]
    name = Path(selected['ensemble_before']).name
    root = WORK / f'plants/deep_s{s}' if deep else directory
    model = DeepONetEnsemble.load(root / name)
    assert model.M == 5 and model.Nx == 19 and model.K == 120 and model.dt == 30
    return model


def rel_l2(pred, obs):
    return float(np.linalg.norm(pred-obs) / np.linalg.norm(obs))


def analyze():
    torch.set_num_threads(2)
    results = []
    for s in range(3):
        models = {m: policy_plant(m,s) for m in ('deep','gru')}
        for split in ('test','ood'):
            profiles = read_json(GRU / f'configs/profiles/{split}.json')['profiles']
            expected = {(s,p['index'],v) for p in profiles for v in p['sumo_seeds']}
            for family in ('deep','gru'):
                replay = load_episodes(split, family)
                keys = sorted(k for k in replay if k[0] == s)
                assert set(keys) == expected
                for first in range(0,len(keys),8):
                    group = keys[first:first+8]
                    samples = []
                    batch_rows = []
                    for k in group:
                        row = replay[k]
                        with np.load(row['file']) as trace:
                            data = {n:trace[n].astype(np.float64) for n in (
                                'mainline_demand','ramp_inflow_vph','density','outflow_vph','ramp_queue','pending_mainline','x_grid')}
                        samples.append(data)
                        rho = data['density']
                        dt = 30/3600
                        dx = np.diff(data['x_grid']) / 1000
                        np.testing.assert_allclose(dx,0.1)
                        profile = next(p for p in profiles if p['index'] == k[1])
                        record = dict(split=split, family=family, seed=s, profile=k[1], traffic_seed=k[2],
                                      demand_family=profile['params'].get('ood','ID'),
                                      road=float(rho.sum()*dx[0]*dt),
                                      queue=float(data['ramp_queue'].sum()*dt),
                                      pending=float(data['pending_mainline'].sum()*dt),
                                      predicted={})
                        for m in ('tts_veh_h','served_veh','offered_veh','mean_action','breakdown','jam_steps',
                                  'episode_queue_mean','episode_queue_max','return','final_queue'):
                            record[m]=row[m]
                        np.testing.assert_allclose(record['road']+record['queue']+record['pending'],row['tts_veh_h'],rtol=0,atol=1e-8)
                        batch_rows.append(record)
                    for model_name, model in models.items():
                        boundaries = np.stack([model.norm.branch_input(a['mainline_demand'],a['ramp_inflow_vph']) for a in samples])
                        density, flow = model.predict_full(boundaries)
                        density = np.maximum(density.mean(axis=0),0).astype(np.float64)
                        flow = np.maximum(flow.mean(axis=0),0).astype(np.float64)
                        for item, a, rho, q_out in zip(batch_rows,samples,density,flow):
                            near_merge = (a['x_grid'] >= 1200) & (a['x_grid'] <= 1400)
                            item['predicted'][model_name] = dict(
                                density_rel=rel_l2(rho,a['density']), flow_rel=rel_l2(q_out,a['outflow_vph']),
                                merge_mae=float(np.abs(rho[near_merge]-a['density'][near_merge]).mean()),
                                road_bias=float(rho.sum()*dt*0.1-item['road']),
                                breakdown=breakdown_flags(rho,30,60)['breakdown'])
                    results.extend(batch_rows)
        print('Reconstructed and cross-scored seed',s,flush=True)
    assert len(results)==756
    (WORK/'episode_diagnostics.json').write_text(json.dumps(results,indent=1,allow_nan=False))


if __name__ == '__main__':
    analyze()
