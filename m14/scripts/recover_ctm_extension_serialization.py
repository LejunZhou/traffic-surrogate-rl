"""Resume completed CTM extension work with undefined recovery rate stored as null.

No training/selection code is changed. Only candidate recovery_rate=NaN with
zero breakdown episodes is converted at the strict JSON serialization boundary.
"""
import copy
import json
import math
from pathlib import Path
import sys

import run_ctm_extension_worker as worker


def serializable_state(data):
    fixed = copy.deepcopy(data)
    for candidate in fixed.get('candidates', []):
        value = candidate.get('recovery_rate')
        if isinstance(value, float) and math.isnan(value) and candidate.get('breakdown_rate') == 0:
            candidate['recovery_rate'] = None
    # Fail closed on nonfinite selection scores or any other unexpected values.
    json.dumps(fixed, allow_nan=False)
    return fixed


def main():
    ext = worker.ext
    args = ext.parser().parse_args(sys.argv[2:])
    seed = int(sys.argv[1])
    out = ext.base.resolve(args.out)
    directory = out / f'seed_{seed}'
    marker = directory / 'development.request.json'
    assert ext.read(marker)['status'] == 'complete', 'Development evaluation must be complete'
    events = ext.rows(out / 'timing.jsonl')
    seconds = sum(e.get('wall_s', 0) for e in events if e['event'] == 'complete'
                  and e['operation'].startswith(f'ppo:seed_{seed}/'))
    assert seconds >= args.min_ppo_seconds, 'Training budget not complete'
    original_write = ext.base.atomic_json
    original_train = ext.base.train_round
    def completed_training_only(args, cfg, run, output):
        assert (run / 'complete.json').exists(), 'Recovery may not start new training'
        return original_train(args, cfg, run, output)
    def write(path, data):
        if Path(path) == directory / 'complete.json':
            fixed = serializable_state(data)
            original_write(out / 'serialization_repair.json', {
                'repair_source_sha256': ext.base.sha(__file__),
                'scope': 'Undefined candidate recovery rate serialized as null when breakdown rate is zero',
                'development_request_sha256': ext.base.sha(marker),
                'training_restarted': False,
                'selection_rule_changed': False})
            print('SERIALIZATION REPAIR: undefined recovery rates stored as null; selection unchanged', flush=True)
            return original_write(path, fixed)
        return original_write(path, data)
    ext.base.atomic_json = write
    ext.base.train_round = completed_training_only
    worker.main()


if __name__ == '__main__':
    main()
