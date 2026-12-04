"""Evaluate development-selected extended checkpoints, excluding parent policies."""
import argparse
import json
import statistics
from pathlib import Path
import extend_ctm_ppo as ext


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, required=True)
    a = p.parse_args()
    seed = a.seed
    source = ext.base.ROOT / ('runs/ctm_ppo_extended_1700k' if seed == 0 else f'runs/ctm_ppo_extended_1700k_s{seed}')
    out = ext.base.ROOT / f'runs/ctm_extended_only_s{seed}'
    state = ext.read(source / f'seed_{seed}/complete.json')
    choices = [c for c in state['candidates'] if c['kind'] == 'extended']
    assert len(choices) == 3
    selected, _ = ext.choose(choices, {c['path']: c for c in choices})
    digest = ext.base.sha(selected['path'])
    assert digest != state['parent_policy_sha256'], 'Must evaluate different, extended weights'
    args = ext.parser().parse_args(['--seeds', str(seed), '--out', str(out)])
    args.store = ext.read(ext.base.resolve(args.parent) / 'request.json')['store']
    out.mkdir(exist_ok=True)
    with ext.base.run_lock(out):
        request = {'seed':seed, 'source_complete_sha256':ext.base.sha(source/f'seed_{seed}/complete.json'),
                   'policy':selected['path'], 'policy_sha256':digest,
                   'selection':'Same development selection rule applied only to the three extended candidates; parent excluded',
                   'scope':'Post-hoc extended-only evaluation requested after parent-inclusive results; no final outcomes used for checkpoint selection',
                   'script_sha256':ext.base.sha(__file__)}
        ext.base.prepare_request(out, request, True)
        directory = out / f'seed_{seed}'
        directory.mkdir(exist_ok=True)
        frozen = {**state, 'policy':selected['path'], 'policy_sha256':digest,
                  'selected_kind':'extended', 'selected_source':selected['path'], 'sumo_dev_return':selected['mean']}
        ext.base.atomic_json(directory/'complete.json', frozen)
        print('EXTENDED CHECKPOINT:', selected['path'], flush=True)
        print('DEVELOPMENT:', json.dumps({k:selected[k] for k in ['mean','tts_veh_h','n_catastrophic']}), flush=True)
        ext.base.evaluate(args, out)
        summary = {'seed':seed,'selection':request['selection'],'policy_sha256':digest,'development':selected,'splits':{}}
        for split in ('test','ood'):
            rows = ext.base.checked_final_rows(directory, frozen, split)
            summary['splits'][split] = {'n':len(rows), **{k:statistics.mean(r[k] for r in rows) for k in ('tts_veh_h','episode_queue_mean','episode_queue_max')}}
        ext.base.atomic_json(out/'summary.json',summary)
        print('EXTENDED-ONLY EVALUATION COMPLETE', flush=True)
        print(json.dumps(summary,indent=2),flush=True)


if __name__ == '__main__':
    main()
