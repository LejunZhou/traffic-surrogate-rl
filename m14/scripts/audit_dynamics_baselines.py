"""Reconstruct the varied-profile ACC comparisons from per-episode SUMO records."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from build_paper_tables import _key, _mean_sd, seed_reduction, table1, traffic_metrics

FAMILIES = {'MLP': 'mlp', 'FNO': 'fno', 'Hybrid CTM': 'ctm_residual'}


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def episode_vector(records, keys):
    tts = {_key(r): float(r['tts_veh_h']) for r in records}
    assert len(tts) == len(records) == len(keys) and set(tts) == set(keys)
    values = np.array([tts[k] for k in keys])
    assert np.isfinite(values).all() and values.min() > 0
    return values


def profile_bootstrap(a, b, keys):
    """Draw policy seeds and shared profiles, retaining traffic-seed triples within profiles."""
    rng = np.random.default_rng(0)
    profiles = sorted({k[:2] for k in keys})
    blocks = [[i for i,k in enumerate(keys) if k[:2] == p] for p in profiles]
    assert {len(g) for g in blocks} == {3}
    a = a[:, blocks].mean(axis=2)
    b = b[:, blocks].mean(axis=2)
    seeds = rng.integers(0,len(a),(5000,len(a),1))
    groups = rng.integers(0,len(profiles),(5000,1,len(profiles)))
    samples = 100*(1-a[seeds,groups].mean(axis=(1,2))/b[seeds,groups].mean(axis=(1,2)))
    return np.quantile(samples,[.025,.975]).tolist()


def audit_policy_selection(run, family, split):
    records = []
    train = [Path(f).name for f in split['train']]
    for seed in range(3):
        folder = run/f'runs/aggregation/{family}_s{seed}'
        study = read(folder/'study.json')
        history = read(folder/'rounds.json')
        best = max(history,key=lambda r:r['best_sumo_val'])
        assert study['A1_round'] == best['round'] and sha(folder/'A1_final.zip') == sha(Path(best['selected_path']))
        assert 1 <= len(history) <= 5 and len(history) == study['rounds']
        policy_hash = sha(folder/'A1_final.zip')
        for row in history:
            j = row['round']
            dev = rows(folder/f'agg_r{j}.jsonl')
            assert len(dev)==54 and len({(r['policy'],_key(r)) for r in dev})==54
            assert len(row['top'])==3 and len({_key(r) for r in dev})==18
            assert row['cumulative_ee']==692+j*54
            for m in range(5):
                saved = read(folder/f'ensemble_r{j}/member_{m}/train_files.json')
                draws = np.random.default_rng(m).integers(0,len(train),len(train))
                training = [Path(f) for f in saved['train']]
                assert Counter(p.name for p in training if p.parent.name=='round0') == Counter(train[i] for i in draws)
                assert Counter(p.parent.name for p in training) == {'round0':486, f'rollouts_r{j}':54}
                assert {Path(f).name for f in saved['val']} == set(split['val'])
        for part in ('test','ood'):
            path = run/f'runs/study/{family}/eval/A1_s{seed}_{part}.jsonl'
            req = read(path.with_suffix('.request.json'))
            assert req['output_sha256']==sha(path)
            assert req['request']['dependencies'][str(folder/'A1_final.zip')]==policy_hash
        records.append(dict(selected_round=best['round'],rounds=len(history),charged_episodes=history[-1]['cumulative_ee'],
                            validation_return=best['best_sumo_val'],policy_sha256=policy_hash))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run','gru','ctm','archive'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    run, gru, ctm, archive = (p.resolve() for p in (args.run,args.gru,args.ctm,args.archive))
    split = read(run/'data/round0/split_index.json')
    audit = {'selection': {}, 'policy': {}, 'paired_reduction': {}, 'model_test': {}}
    seed_reports = {family: read(run/f'runs/study/{family}/summary.json') for family in FAMILIES.values()}
    for name, family in FAMILIES.items():
        audit['selection'][name] = audit_policy_selection(run, family, split)
    for part in ('test','ood'):
        profiles = read(run/f'configs/profiles/{part}.json')['profiles']
        keys = sorted((p['set'],p['index'],s) for p in profiles for s in p['sumo_seeds'])
        assert len(keys) == (90 if part=='test' else 36)
        replay = rows(gru/f'runs/reference_eval/{part}.jsonl')
        assert len(replay) == 3*len(keys)
        by_method = {}
        for name in [*FAMILIES,'GRU-direct','DeepONet','Calibrated CTM']:
            per_seed = []
            metrics = []
            for seed in range(3):
                if name=='Calibrated CTM':
                    source = rows(ctm/f'seed_{seed}/{part}.jsonl')
                elif name=='DeepONet':
                    source = [r for r in replay if Path(r['policy']).name==f'deeponet_s{seed}.zip']
                elif name=='GRU-direct':
                    source = rows(gru/f'runs/study/gru_direct/eval/A1_s{seed}_{part}.jsonl')
                else:
                    source = rows(run/f'runs/study/{FAMILIES[name]}/eval/A1_s{seed}_{part}.jsonl')
                per_seed.append(episode_vector(source,keys))
                metrics.append(traffic_metrics(source))
            by_method[name] = np.array(per_seed)
            summary = {metric: _mean_sd([r[metric] for r in metrics]) for metric in ('tts','mean_queue','max_queue','breakdown_rate')}
            if name in FAMILIES:
                recorded = seed_reports[FAMILIES[name]]['per_seed']
                assert np.allclose(summary['tts']['per_seed'],[recorded[str(s)][part]['tts'] for s in range(3)])
            audit['policy'].setdefault(name,{})[part] = summary
        comparisons = [(name,'DeepONet') for name in (*FAMILIES, 'GRU-direct', 'Calibrated CTM')]
        comparisons += [('Hybrid CTM','Calibrated CTM'),('MLP','GRU-direct'),('FNO','MLP')]
        for method, ref in comparisons:
            a,b = by_method[method],by_method[ref]
            estimate = seed_reduction([np.column_stack((x,y)) for x,y in zip(a,b)])
            estimate['profile_block_ci95_pct'] = profile_bootstrap(a,b,keys)
            audit['paired_reduction'].setdefault(f'{method} vs {ref}',{})[part] = estimate
    for name in (*FAMILIES,'GRU-direct','DeepONet','Calibrated CTM'):
        if name in FAMILIES:
            fam = FAMILIES[name]
            folders = [run/f'runs/aggregation/{fam}_s{s}/ensemble_r{row["rounds"]}' for s,row in enumerate(audit['selection'][name])]
        elif name=='GRU-direct':
            folders = sorted((gru/'runs/aggregation').glob('gru_direct_s*/ensemble_r4'))
        elif name=='DeepONet':
            folders = sorted((archive/'runs/aggregation').glob('m14_s*/ensemble_r*/eval_test_rows.jsonl'))
            folders = [p.parent for p in folders]
        else:
            folders = [run/'runs/calibrated_ctm/round0']
        assert len(folders) == (1 if name=='Calibrated CTM' else 3)
        for folder in folders:
            held = rows(folder/'eval_test_rows.jsonl')
            assert len(held)==101 and {Path(r['file']).name for r in held} == set(split['test'])
        scores = [table1(p)['splits']['test'] for p in folders]
        audit['model_test'][name] = {metric:_mean_sd([s[metric] for s in scores]) for metric in
                                     ('rel_l2_density','rel_l2_flow','return_rel_err')}
    (run/'results_verified.json').write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n')
    print(run/'results_verified.json')


if __name__ == '__main__':
    main()
