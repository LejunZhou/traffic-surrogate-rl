"""Run one extension seed per runtime without changing the frozen experiment code."""
import os
import socket
import sys
import extend_ctm_ppo as ext


def main():
    worker_seed = int(sys.argv[1])
    args = ext.parser().parse_args(sys.argv[2:])
    if worker_seed not in args.seeds:
        raise ValueError('Worker seed must belong to the frozen request')
    parent, out = ext.base.resolve(args.parent), ext.base.resolve(args.out)
    if parent == out or parent in out.parents or out in parent.parents:
        raise ValueError('Output must be a sibling study')
    original = ext.read(parent / 'request.json')
    if args.config != 'configs/ppo.yaml' or args.torch_threads != original['torch_threads']:
        raise ValueError('Keep parent configuration and thread count')
    if os.environ.get('SCENARIO_OVERLAY'):
        raise ValueError('Scenario overlays forbidden')
    args.store = original['store']
    cost = ext.read(ext.base.resolve(args.cost_basis))
    out.mkdir(parents=True, exist_ok=True)
    with ext.base.run_lock(out, args.recover_lock):
        ext.base.prepare_request(out, ext.request(args, parent, cost), args.resume)
        ownership = {'worker_seed': worker_seed, 'request_seeds': args.seeds,
                     'worker_source_sha256': ext.base.sha(__file__),
                     'execution': 'Dedicated runtime; only worker_seed is trained and evaluated'}
        manifest = out / 'worker_request.json'
        if manifest.exists() and ext.read(manifest) != ownership:
            raise ValueError('Worker ownership changed')
        ext.base.atomic_json(manifest, ownership)
        print(f'DEDICATED WORKER seed={worker_seed} host={socket.gethostname()} cpus={os.cpu_count()}', flush=True)
        args.seeds = [worker_seed]
        if args.resume:
            os.environ['M14_RECOVER_INTERRUPTED'] = '1'
        if args.stage in ('all', 'train'):
            ext.train_seed(args, parent, out, worker_seed)
        if args.stage in ('all', 'evaluate'):
            ext.base.evaluate(args, out)
        if args.stage in ('all', 'report'):
            ext.report(args, out, cost)


if __name__ == '__main__':
    main()
