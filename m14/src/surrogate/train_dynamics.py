"""Train one-step dynamics with observed states and select by full free rollouts."""
import csv
import json
import time

import numpy as np
import torch
import yaml

from surrogate.dynamics import empty_state, free_rollout, make_model


def arrays(store, files, norm):
    cache = {}
    for file in sorted(set(files)):
        with np.load(store / file, allow_pickle=False) as a:
            rho = norm.density_to_z(a['density'].T)
            q = a['outflow_vph'] / norm.flow_scale
            y = np.column_stack((rho, q))
            forcing = np.column_stack((a['mainline_demand'] / norm.demand_scale,
                                       a['ramp_inflow_vph'] / norm.inflow_scale,
                                       np.arange(len(q)) / len(q)))
            cache[file] = (forcing, y)
    return tuple(torch.tensor(np.stack(v), dtype=torch.float32) for v in zip(*(cache[f] for f in files)))


def relative_errors(pred, true, norm):
    rho, q = norm.z_to_density(pred[..., :-1]), pred[..., -1]
    r_true, q_true = norm.z_to_density(true[..., :-1]), true[..., -1]
    rel_r = torch.linalg.vector_norm(rho-r_true, dim=(1, 2)) / torch.linalg.vector_norm(r_true, dim=(1, 2)).clamp_min(1e-6)
    rel_q = (q-q_true).norm(dim=1) / q_true.norm(dim=1).clamp_min(1e-6)
    return {'val_rel_l2_density': rel_r.mean().item(), 'val_rel_l2_flow': rel_q.mean().item(),
            'val_rel_l2': (rel_r + rel_q).mean().item()}


def train(cfg, norm, member, seed, bootstrap_seed, out, store, train_files, val_files, ckpt, finetune, epochs_override):
    from surrogate.train_plant import _save, cosine_lr

    start = time.monotonic()
    if ckpt is None and "member_params" in cfg["model"]:
        cfg["model"]["params"] = dict(cfg["model"]["member_params"][member])
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    (out / 'train_files.json').write_text(json.dumps(dict(train=train_files, val=val_files, bootstrap_seed=bootstrap_seed)))
    tc = cfg['training']
    ft = cfg['finetune']
    epochs = epochs_override or (ft['epochs'] if finetune else tc['n_epochs'])
    model = make_model(cfg)
    if ckpt is not None:
        model.load_state_dict(ckpt['model_state_dict'])
    inputs, y = arrays(store, train_files, norm)
    vu, vy = arrays(store, val_files, norm)
    if cfg['model']['family'] in ('ctm_residual', 'ctm_calibrated'):
        from surrogate.ctm_residual import fit_candidates
        iterator = fit_candidates(model, inputs, y, vu, vy, norm, cfg, seed, finetune)
    else:
        iterator = neural_epochs(model, inputs, y, vu, vy, norm, cfg, epochs, finetune, cosine_lr)
    best = {'metric': float('inf')}
    with (out / 'metrics.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=['epoch', 'train_loss', 'wall_s', 'val_rel_l2_density', 'val_rel_l2_flow', 'val_rel_l2'])
        writer.writeheader()
        for epoch, loss, metrics in iterator:
            row = dict(epoch=epoch, train_loss=loss, wall_s=time.monotonic()-start, **metrics)
            writer.writerow(row)
            f.flush()
            if metrics and metrics['val_rel_l2'] < best['metric']:
                best = dict(metric=metrics['val_rel_l2'], epoch=epoch, **metrics)
                _save(out/'best.pt', model, cfg, norm, epoch, train_files, member, seed, best, bootstrap_seed)
    if 'epoch' not in best:
        raise ValueError('no finite validation checkpoint')
    _save(out/'last.pt', model, cfg, norm, epoch, train_files, member, seed, best, bootstrap_seed)
    (out/'best.json').write_text(json.dumps(best, indent=2))
    return best


def neural_epochs(model, u, y, vu, vy, norm, cfg, epochs, finetune, schedule):
    tc, band = cfg['training'], cfg['data']['band']
    n, horizon, dim = y.shape
    init = empty_state(n, dim-1, norm, y.device)
    previous = torch.cat((init[:, None], y[:, :-1]), dim=1)
    grid = torch.tensor(cfg['data']['geometry']['x_grid_m'])
    weights = torch.where((y[..., :-1] > norm.density_to_z(band['rho_min'])) & (grid <= band['x_max_m']),
                          1. + band['weight'], 1.)
    lr = cfg['finetune']['lr'] if finetune else tc['lr']
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=tc['weight_decay'])
    for epoch in range(1, epochs+1):
        optim.param_groups[0]['lr'] = schedule(epoch-1, epochs, 0 if finetune else tc['warmup_epochs'], lr)
        model.train()
        losses = []
        for batch in torch.randperm(n).split(tc['batch_size']):
            times = torch.randint(horizon, (len(batch), tc['steps_per_trajectory']))
            ids = batch[:, None].expand_as(times).reshape(-1)
            k = times.flatten()
            pred = model(previous[ids, k], u[ids, k])
            err = (pred-y[ids, k]).square()
            w = weights[ids, k]
            loss = (w * err[:, :-1]).sum()/w.sum() + cfg['data']['outflow_weight'] * err[:, -1].mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc['grad_clip_norm'])
            optim.step()
            losses.append(loss.detach())
        metrics = {}
        if epoch == 1 or epoch == epochs or epoch % tc['eval_every'] == 0:
            model.eval()
            with torch.inference_mode():
                metrics = relative_errors(free_rollout(model, vu, norm, dim-1), vy, norm)
        yield epoch, torch.stack(losses).mean().item(), metrics
